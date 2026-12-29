from unittest.mock import Mock

import torch
import pytest

from gliner.decoding.decoder import (
    Span,
    SpanDecoder,
    TokenDecoder,
    BaseSpanDecoder,
    SpanRelexDecoder,
    TokenRelexDecoder,
    SpanGenerativeDecoder,
    _decode_relations_batch,
)


class TestSpanDecoder:
    """Test suite for SpanDecoder class."""

    @pytest.fixture
    def basic_config(self):
        """Fixture providing basic configuration."""
        config = Mock()
        config.max_width = 10
        return config

    @pytest.fixture
    def basic_inputs(self):
        """Fixture providing basic inputs for span decoding."""
        batch_size = 2
        seq_length = 5
        max_width = 3
        num_classes = 2

        # Create logits: (B, L, K, C)
        logits = torch.randn(batch_size, seq_length, max_width, num_classes)

        # Set some values high to ensure they pass threshold
        logits[0, 0, 0, 0] = 5.0  # High confidence span
        logits[0, 1, 1, 1] = 4.0  # Another high confidence span
        logits[1, 0, 0, 0] = 3.0  # High confidence in second batch

        tokens = [
            ['The', 'quick', 'brown', 'fox', 'jumps'],
            ['Hello', 'world', 'test', 'sentence', 'here']
        ]

        id_to_classes = {1: 'PERSON', 2: 'LOCATION'}

        return {
            'logits': logits,
            'tokens': tokens,
            'id_to_classes': id_to_classes,
            'batch_size': batch_size,
            'seq_length': seq_length,
            'max_width': max_width,
            'num_classes': num_classes
        }

    def test_output_structure(self, basic_config, basic_inputs):
        """Should return list of lists with correct batch size."""
        decoder = SpanDecoder(basic_config)

        result = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=basic_inputs['id_to_classes'],
            model_output=basic_inputs['logits'],
            threshold=0.5
        )

        assert isinstance(result, list)
        assert len(result) == basic_inputs['batch_size']
        assert all(isinstance(spans, list) for spans in result)

    def test_span_tuple_format(self, basic_config, basic_inputs):
        """Should return spans in format (start, end, entity_type, score)."""
        decoder = SpanDecoder(basic_config)

        result = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=basic_inputs['id_to_classes'],
            model_output=basic_inputs['logits'],
            threshold=0.5
        )

        for batch_spans in result:
            for span in batch_spans:
                assert isinstance(span, Span)
                assert isinstance(span.start, int)
                assert isinstance(span.end, int)
                assert isinstance(span.entity_type, str)
                assert isinstance(span.score, float)

    def test_threshold_filtering(self, basic_config, basic_inputs):
        """Should filter spans based on threshold."""
        decoder = SpanDecoder(basic_config)

        # Low threshold should return more spans
        result_low = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=basic_inputs['id_to_classes'],
            model_output=basic_inputs['logits'],
            threshold=0.1
        )

        # High threshold should return fewer spans
        result_high = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=basic_inputs['id_to_classes'],
            model_output=basic_inputs['logits'],
            threshold=0.99
        )

        total_low = sum(len(spans) for spans in result_low)
        total_high = sum(len(spans) for spans in result_high)

        assert total_low >= total_high

    def test_span_boundaries(self, basic_config, basic_inputs):
        """Should respect sentence boundaries."""
        decoder = SpanDecoder(basic_config)

        result = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=basic_inputs['id_to_classes'],
            model_output=basic_inputs['logits'],
            threshold=0.5
        )

        for i, batch_spans in enumerate(result):
            for span in batch_spans:
                # End should not exceed sentence length
                assert span.end <= len(basic_inputs['tokens'][i])
                # Start should be valid
                assert span.start >= 0

    @pytest.mark.parametrize("multi_label", [False, True])
    def test_python_flat_search_checks_both_neighbors(self, basic_config, monkeypatch, multi_label):
        monkeypatch.setattr("gliner.decoding.decoder._cpp_greedy_search_spans", None)
        right = Span(7, 10, "A", 0.9)
        left = Span(1, 3, "B", 0.8)
        same = Span(1, 3, "C", 0.7)
        middle = Span(4, 6, "D", 0.4)
        spans = [
            right,
            left,
            same,
            Span(3, 4, "E", 0.6),  # touches the left endpoint
            Span(5, 7, "F", 0.5),  # touches the right endpoint
            middle,
        ]
        result = SpanDecoder(basic_config).greedy_search(spans, flat_ner=True, multi_label=multi_label)
        assert result == ([left, same, middle, right] if multi_label else [left, middle, right])

    def test_flat_ner_removes_overlaps(self, basic_config):
        """Should remove overlapping spans when flat_ner=True."""
        decoder = SpanDecoder(basic_config)

        # Create logits with overlapping high-confidence spans
        logits = torch.ones(1, 5, 3, 2) * -5.0
        logits[0, 0, 0, 0] = 5.0  # Span (0, 0, PERSON)
        logits[0, 0, 1, 1] = 4.0  # Overlapping span (0, 1, LOCATION)

        tokens = [['A', 'B', 'C', 'D', 'E']]
        id_to_classes = {1: 'PERSON', 2: 'LOCATION'}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=logits,
            threshold=0.5,
            flat_ner=True
        )

        # Should keep only the higher scoring span
        assert len(result[0]) == 1
        assert result[0][0].entity_type == 'PERSON'  # Higher score wins

    def test_nested_ner_keeps_overlaps(self, basic_config):
        """Should keep overlapping spans when flat_ner=False."""
        decoder = SpanDecoder(basic_config)

        # Create logits with nested spans
        logits = torch.ones(1, 5, 3, 2) * -5.0
        logits[0, 0, 0, 0] = 5.0  # Span (0, 0)
        logits[0, 0, 2, 1] = 4.0  # Span (0, 2) contains (0, 0)

        tokens = [['A', 'B', 'C', 'D', 'E']]
        id_to_classes = {1: 'PERSON', 2: 'LOCATION'}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=logits,
            threshold=0.5,
            flat_ner=False
        )

        # Should keep both nested spans
        assert len(result[0]) == 2

    def test_per_sample_id_to_classes(self, basic_config, basic_inputs):
        """Should handle per-sample id_to_classes mappings."""
        decoder = SpanDecoder(basic_config)

        # Different classes for each sample
        id_to_classes_list = [
            {1: 'PERSON', 2: 'ORG'},
            {1: 'LOCATION', 2: 'DATE'}
        ]

        result = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=id_to_classes_list,
            model_output=basic_inputs['logits'],
            threshold=0.5
        )

        # Check that different classes are used
        if len(result[0]) > 0 and len(result[1]) > 0:
            # Classes should come from respective mappings
            batch_0_types = {span.entity_type for span in result[0]}
            batch_1_types = {span.entity_type for span in result[1]}

            assert batch_0_types.issubset({'PERSON', 'ORG'})
            assert batch_1_types.issubset({'LOCATION', 'DATE'})

    def test_ragged_per_sample_id_to_classes(self, basic_config, basic_inputs):
        """Per-sample mappings of DIFFERENT sizes must decode without raising.

        The class dimension is padded to the batch-wide maximum, so a sample with fewer labels
        still carries scores in class slots it never asked for. Those slots have no entry in that
        sample's id_to_class and previously raised KeyError.
        """
        decoder = SpanDecoder(basic_config)

        # sample 0 has two classes, sample 1 only one -- logits still have C=2
        id_to_classes_list = [{1: 'PERSON', 2: 'ORG'}, {1: 'LOCATION'}]

        result = decoder.decode(
            tokens=basic_inputs['tokens'],
            id_to_classes=id_to_classes_list,
            model_output=basic_inputs['logits'],
            threshold=0.5,
        )

        assert {span.entity_type for span in result[0]}.issubset({'PERSON', 'ORG'})
        assert {span.entity_type for span in result[1]}.issubset({'LOCATION'})

    def test_ragged_per_sample_id_to_classes_single_item(self, basic_config):
        """Same guard on the B == 1 path, which decodes per item rather than per batch."""
        decoder = SpanDecoder(basic_config)

        logits = torch.full((1, 3, 2, 3), -10.0)
        logits[0, 0, 0, 0] = 5.0   # class 1 -- present in the mapping
        logits[0, 1, 0, 2] = 5.0   # class 3 -- a padding slot, must be ignored

        result = decoder.decode(
            tokens=[['Alice', 'met', 'Bob']],
            id_to_classes=[{1: 'PERSON'}],
            model_output=logits,
            threshold=0.5,
        )

        assert {span.entity_type for span in result[0]} == {'PERSON'}

    def test_return_class_probs_excludes_padded_classes_single_item(self, basic_config):
        """The B == 1 path should report probabilities only for mapped classes."""
        decoder = SpanDecoder(basic_config)
        logits = torch.tensor([[[[5.0, 10.0, 9.0]]]])

        result = decoder.decode(
            tokens=[["Alice"]],
            id_to_classes=[{1: "PERSON"}],
            model_output=logits,
            threshold=0.5,
            return_class_probs=True,
        )

        assert len(result[0]) == 1
        assert result[0][0].class_probs == pytest.approx(
            {"PERSON": torch.sigmoid(torch.tensor(5.0)).item()}
        )

    def test_return_class_probs_excludes_padded_classes_batched(self, basic_config):
        """The vectorized path should not expose another row's padded class slots."""
        decoder = SpanDecoder(basic_config)
        logits = torch.tensor(
            [
                [[[5.0, -1.0, 100.0]]],
                [[[4.0, 100.0, 100.0]]],
            ]
        )

        result = decoder.decode(
            tokens=[["Alice"], ["Kyiv"]],
            id_to_classes=[
                {1: "PERSON", 2: "ORG"},
                {1: "PLACE"},
            ],
            model_output=logits,
            threshold=0.5,
            return_class_probs=True,
        )

        assert len(result[0]) == 1
        assert len(result[1]) == 1
        assert result[0][0].class_probs == pytest.approx(
            {
                "PERSON": torch.sigmoid(torch.tensor(5.0)).item(),
                "ORG": torch.sigmoid(torch.tensor(-1.0)).item(),
            }
        )
        assert result[1][0].class_probs == pytest.approx(
            {"PLACE": torch.sigmoid(torch.tensor(4.0)).item()}
        )

    def test_return_class_probs_excludes_padded_classes_explicit_spans(self, basic_config):
        """Explicit-span decoding should rank only classes present in the row mapping."""
        decoder = SpanDecoder(basic_config)
        logits = torch.tensor([[[5.0, 4.0, 100.0, 90.0, 80.0, 70.0, 60.0]]])

        result = decoder.decode(
            tokens=[["Alice"]],
            id_to_classes=[{1: "PERSON", 2: "ORG"}],
            model_output=logits,
            span_idx=torch.tensor([[[0, 0]]]),
            span_mask=torch.tensor([[True]]),
            threshold=0.5,
            return_class_probs=True,
        )

        assert len(result[0]) == 1
        assert result[0][0].class_probs == pytest.approx(
            {
                "PERSON": torch.sigmoid(torch.tensor(5.0)).item(),
                "ORG": torch.sigmoid(torch.tensor(4.0)).item(),
            }
        )

    def test_empty_predictions(self, basic_config):
        """Should handle case with no predictions above threshold."""
        decoder = SpanDecoder(basic_config)

        # All low confidence
        logits = torch.ones(1, 3, 2, 2) * -10.0
        tokens = [['A', 'B', 'C']]
        id_to_classes = {1: 'PERSON', 2: 'LOCATION'}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=logits,
            threshold=0.5
        )

        assert len(result) == 1
        assert len(result[0]) == 0

    def test_per_sample_thresholds(self, basic_config):
        """Should apply threshold independently for each batch item."""
        decoder = SpanDecoder(basic_config)

        logits = torch.ones(2, 2, 1, 1) * -5.0
        logits[0, 0, 0, 0] = 1.0
        logits[1, 0, 0, 0] = 1.0
        tokens = [["A", "B"], ["C", "D"]]
        id_to_classes = {1: "TYPE"}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=logits,
            threshold=[0.5, 0.9],
        )

        assert len(result[0]) == 1
        assert result[1] == []

    def test_per_sample_flat_ner(self, basic_config):
        """Should apply flat/nested NER independently for each batch item."""
        decoder = SpanDecoder(basic_config)

        logits = torch.ones(2, 4, 3, 1) * -5.0
        logits[0, 0, 0, 0] = 5.0
        logits[0, 0, 2, 0] = 4.0
        logits[1, 0, 0, 0] = 5.0
        logits[1, 0, 2, 0] = 4.0
        tokens = [["A", "B", "C", "D"], ["E", "F", "G", "H"]]
        id_to_classes = {1: "TYPE"}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=logits,
            threshold=0.5,
            flat_ner=[True, False],
        )

        assert len(result[0]) == 1
        assert len(result[1]) == 2

    def test_per_sample_multi_label(self, basic_config):
        """Should apply multi-label overlap handling per batch item."""
        decoder = SpanDecoder(basic_config)

        logits = torch.ones(2, 2, 1, 2) * -5.0
        logits[0, 0, 0, 0] = 5.0
        logits[0, 0, 0, 1] = 4.0
        logits[1, 0, 0, 0] = 5.0
        logits[1, 0, 0, 1] = 4.0
        tokens = [["A", "B"], ["C", "D"]]
        id_to_classes = {1: "A", 2: "B"}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=logits,
            threshold=0.5,
            flat_ner=True,
            multi_label=[False, True],
        )

        assert len(result[0]) == 1
        assert len(result[1]) == 2

    def test_per_sample_parameter_length_validation(self, basic_config):
        """Should reject per-sample controls with the wrong batch length."""
        decoder = SpanDecoder(basic_config)
        logits = torch.ones(2, 2, 1, 1)

        with pytest.raises(ValueError, match="threshold must have length 2"):
            decoder.decode(
                tokens=[["A"], ["B"]],
                id_to_classes={1: "TYPE"},
                model_output=logits,
                threshold=[0.5],
            )


class TestSpanGenerativeDecoder:
    """Test suite for SpanGenerativeDecoder class."""

    @pytest.fixture
    def prompt_mode_config(self):
        """Fixture for prompt mode configuration."""
        config = Mock()
        config.max_width = 10
        config.decoder_mode = 'prompt'
        config.labels_decoder = True
        return config

    @pytest.fixture
    def span_mode_config(self):
        """Fixture for span mode configuration."""
        config = Mock()
        config.max_width = 10
        config.decoder_mode = 'span'
        config.labels_decoder = True
        return config

    @pytest.fixture
    def generative_inputs(self):
        """Fixture providing inputs for generative decoding."""
        batch_size = 2
        seq_length = 5
        max_width = 3
        num_classes = 2

        logits = torch.randn(batch_size, seq_length, max_width, num_classes)
        logits[0, 0, 0, 0] = 5.0
        logits[0, 1, 1, 1] = 4.0
        logits[1, 0, 0, 0] = 3.0

        tokens = [
            ['The', 'quick', 'brown', 'fox', 'jumps'],
            ['Hello', 'world', 'test', 'sentence', 'here']
        ]

        id_to_classes = {1: 'TYPE_1', 2: 'TYPE_2'}

        # Generated labels for prompt mode
        gen_labels = ['John Doe', 'Jane Smith', 'New York', 'California']

        return {
            'logits': logits,
            'tokens': tokens,
            'id_to_classes': id_to_classes,
            'gen_labels': gen_labels,
            'batch_size': batch_size
        }

    def test_prompt_mode_replaces_class_names(self, prompt_mode_config, generative_inputs):
        """Should replace class names with generated labels in prompt mode."""
        decoder = SpanGenerativeDecoder(prompt_mode_config)

        result = decoder.decode(
            tokens=generative_inputs['tokens'],
            id_to_classes=generative_inputs['id_to_classes'],
            model_output=generative_inputs['logits'],
            gen_labels=generative_inputs['gen_labels'],
            threshold=0.5
        )

        # Check that generated labels appear in results
        all_types = set()
        for batch_spans in result:
            for span in batch_spans:
                # In prompt mode, `entity_type` holds the generated label.
                all_types.add(span.entity_type)

        # Generated labels should be used
        assert all_types.intersection(set(generative_inputs['gen_labels']))

    def test_span_mode_adds_generated_labels(self, span_mode_config, generative_inputs):
        """Should add generated labels to spans in span mode."""
        decoder = SpanGenerativeDecoder(span_mode_config)

        # Create sel_idx for span mode
        sel_idx = torch.tensor([[0, 3, -1], [0, -1, -1]])

        result = decoder.decode(
            tokens=generative_inputs['tokens'],
            id_to_classes=generative_inputs['id_to_classes'],
            model_output=generative_inputs['logits'],
            gen_labels=generative_inputs['gen_labels'],
            sel_idx=sel_idx,
            threshold=0.5
        )

        # In span mode, spans carry generated labels alongside the entity type
        for batch_spans in result:
            for span in batch_spans:
                assert isinstance(span, Span)
                # generated_labels may be None or a list of strings
                assert span.generated_labels is None or isinstance(span.generated_labels, list)

    def test_update_id_to_classes_with_generated(self, prompt_mode_config):
        """Should correctly map generated labels to class IDs."""
        decoder = SpanGenerativeDecoder(prompt_mode_config)

        id_to_classes = {1: 'TYPE_1', 2: 'TYPE_2'}
        gen_labels = ['Label_A', 'Label_B', 'Label_C', 'Label_D']
        batch_size = 2

        result = decoder._update_id_to_classes_with_generated(
            id_to_classes, gen_labels, batch_size
        )

        assert isinstance(result, list)
        assert len(result) == batch_size

        # First batch should map to first 2 labels
        assert result[0] == {1: 'Label_A', 2: 'Label_B'}

        # Second batch should map to next 2 labels
        assert result[1] == {1: 'Label_C', 2: 'Label_D'}

    def test_build_span_label_map_for_batch(self, span_mode_config):
        """Should build correct mapping from flat indices to labels."""
        decoder = SpanGenerativeDecoder(span_mode_config)

        # sel_idx: (B, M) where each value is flat span index
        sel_idx = torch.tensor([
            [0, 5, -1],  # Two valid spans in first batch
            [2, -1, -1]   # One valid span in second batch
        ])

        gen_labels = ['L1', 'L2', 'L3']  # 3 labels for 3 valid spans
        num_gen_sequences = 1

        result = decoder._build_span_label_map_for_batch(
            sel_idx, gen_labels, num_gen_sequences
        )

        assert len(result) == 2  # Two batch elements

        # First batch should have mapping for indices 0 and 5
        assert 0 in result[0]
        assert 5 in result[0]
        assert result[0][0] == ['L1']
        assert result[0][5] == ['L2']

        # Second batch should have mapping for index 2
        assert 2 in result[1]
        assert result[1][2] == ['L3']

    def test_multiple_gen_sequences(self, span_mode_config):
        """Should handle multiple generated sequences per span."""
        decoder = SpanGenerativeDecoder(span_mode_config)

        sel_idx = torch.tensor([[0, 3, -1]])  # Two valid spans
        gen_labels = ['L1_1', 'L1_2', 'L2_1', 'L2_2']  # 2 sequences per span
        num_gen_sequences = 2

        result = decoder._build_span_label_map_for_batch(
            sel_idx, gen_labels, num_gen_sequences
        )

        # Each span should have 2 labels
        assert result[0][0] == ['L1_1', 'L1_2']
        assert result[0][3] == ['L2_1', 'L2_2']

    def test_fallback_to_standard_decoding(self, prompt_mode_config, generative_inputs):
        """Should fall back to standard decoding when gen_labels not provided."""
        decoder = SpanGenerativeDecoder(prompt_mode_config)

        result = decoder.decode(
            tokens=generative_inputs['tokens'],
            id_to_classes=generative_inputs['id_to_classes'],
            model_output=generative_inputs['logits'],
            threshold=0.5
        )

        # Fallback path: no generated labels attached to spans
        for batch_spans in result:
            for span in batch_spans:
                assert isinstance(span, Span)
                assert span.generated_labels is None


class TestSpanRelexDecoder:
    """Test suite for SpanRelexDecoder class."""

    @pytest.fixture
    def relex_config(self):
        """Fixture for relation extraction configuration."""
        config = Mock()
        config.max_width = 10
        return config

    @pytest.fixture
    def relex_inputs(self):
        """Fixture providing inputs for relation extraction."""
        batch_size = 2
        seq_length = 5
        max_width = 3
        num_classes = 2
        num_relations = 2
        max_pairs = 4

        # Entity logits
        logits = torch.randn(batch_size, seq_length, max_width, num_classes)
        logits[0, 0, 0, 0] = 5.0  # Entity 1
        logits[0, 2, 0, 1] = 4.0  # Entity 2
        logits[1, 0, 0, 0] = 3.0  # Entity 3

        # Attach relation attributes directly to the tensor
        logits.rel_idx = torch.tensor([
            [[0, 1], [1, 0], [-1, -1], [-1, -1]],  # Batch 0: 2 pairs
            [[0, 0], [-1, -1], [-1, -1], [-1, -1]]  # Batch 1: 1 pair
        ])
        logits.rel_logits = torch.randn(batch_size, max_pairs, num_relations)
        logits.rel_logits[0, 0, 0] = 5.0  # High confidence relation
        logits.rel_mask = torch.tensor([
            [True, True, False, False],
            [True, False, False, False]
        ])

        model_output = logits

        tokens = [
            ['The', 'quick', 'brown', 'fox', 'jumps'],
            ['Hello', 'world', 'test', 'sentence', 'here']
        ]

        id_to_classes = {1: 'PERSON', 2: 'ORG'}
        rel_id_to_classes = {1: 'WORKS_AT', 2: 'LOCATED_IN'}

        return {
            'model_output': model_output,
            'logits': logits,
            'tokens': tokens,
            'id_to_classes': id_to_classes,
            'rel_id_to_classes': rel_id_to_classes,
            'batch_size': batch_size
        }

    def test_output_structure(self, relex_config, relex_inputs):
        """Should return tuple of (spans, relations)."""
        decoder = SpanRelexDecoder(relex_config)

        spans, relations = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            rel_id_to_classes=relex_inputs['rel_id_to_classes'],
            threshold=0.5
        )

        assert isinstance(spans, list)
        assert isinstance(relations, list)
        assert len(spans) == relex_inputs['batch_size']
        assert len(relations) == relex_inputs['batch_size']

    def test_span_format(self, relex_config, relex_inputs):
        """Should return spans in correct format."""
        decoder = SpanRelexDecoder(relex_config)

        spans, _ = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            rel_id_to_classes=relex_inputs['rel_id_to_classes'],
            threshold=0.5
        )

        for batch_spans in spans:
            for span in batch_spans:
                assert isinstance(span, Span)
                assert isinstance(span.start, int)
                assert isinstance(span.end, int)
                assert isinstance(span.entity_type, str)
                assert isinstance(span.score, float)

    def test_relation_format(self, relex_config, relex_inputs):
        """Should return relations in format (head_idx, relation_label, tail_idx, score)."""
        decoder = SpanRelexDecoder(relex_config)

        _, relations = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            rel_id_to_classes=relex_inputs['rel_id_to_classes'],
            threshold=0.5
        )

        for batch_relations in relations:
            for relation in batch_relations:
                assert len(relation) == 4
                head_idx, rel_label, tail_idx, score = relation
                assert isinstance(head_idx, int)
                assert isinstance(rel_label, str)
                assert isinstance(tail_idx, int)
                assert isinstance(score, float)

    def test_filters_invalid_indices(self, relex_config, relex_inputs):
        """Should filter relations with invalid entity indices."""
        decoder = SpanRelexDecoder(relex_config)

        # Modify model output to have invalid indices
        relex_inputs['model_output'].rel_idx[0, 0] = torch.tensor([0, 99])  # Invalid tail

        _, relations = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            rel_id_to_classes=relex_inputs['rel_id_to_classes'],
            threshold=0.5
        )

        # Relations with invalid indices should be filtered
        for batch_relations in relations:
            for relation in batch_relations:
                head_idx, _, tail_idx, _ = relation
                assert head_idx >= 0
                assert tail_idx >= 0

    def test_respects_relation_mask(self, relex_config, relex_inputs):
        """Should only decode relations where mask is True."""
        decoder = SpanRelexDecoder(relex_config)

        _, relations = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            rel_id_to_classes=relex_inputs['rel_id_to_classes'],
            threshold=0.5
        )

        # Masked positions should not produce relations
        # In batch 0, positions 2 and 3 are masked out
        # This is indirect - we just verify no errors occur
        assert isinstance(relations, list)

    def test_no_relations_when_not_requested(self, relex_config, relex_inputs):
        """Should return empty relations when rel_id_to_classes is None."""
        decoder = SpanRelexDecoder(relex_config)

        spans, relations = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            threshold=0.5
        )

        # Should return empty relations for each batch
        assert all(len(rels) == 0 for rels in relations)

    def test_handles_missing_relation_outputs(self, relex_config, relex_inputs):
        """Should handle model output without relation predictions."""
        decoder = SpanRelexDecoder(relex_config)

        # Remove relation attributes
        delattr(relex_inputs['model_output'], 'rel_idx')

        spans, relations = decoder.decode(
            tokens=relex_inputs['tokens'],
            id_to_classes=relex_inputs['id_to_classes'],
            model_output=relex_inputs['model_output'],
            rel_id_to_classes=relex_inputs['rel_id_to_classes'],
            threshold=0.5
        )

        # Should still decode spans
        assert len(spans) > 0
        # Relations should be empty
        assert all(len(rels) == 0 for rels in relations)


@pytest.mark.parametrize("decoder_class", [SpanRelexDecoder, TokenRelexDecoder])
def test_relex_decoders_mask_ragged_relation_classes(decoder_class):
    """Padded relation classes must not enter decoding for a row with fewer labels."""
    decoder = decoder_class(Mock())
    spans = [
        [Span(0, 0, "A", 0.9), Span(1, 1, "B", 0.8)],
        [Span(0, 0, "X", 0.9), Span(1, 1, "Y", 0.8)],
    ]
    rel_idx = torch.tensor([[[0, 1]], [[0, 1]]])
    rel_logits = torch.full((2, 1, 2), -10.0)
    rel_logits[0, 0, 1] = 5.0  # valid class 2 for sample 0
    rel_logits[1, 0, 0] = 5.0  # valid class 1 for sample 1
    rel_logits[1, 0, 1] = 10.0  # padded class 2 for sample 1

    decode_kwargs = {
        "spans": spans,
        "rel_idx": rel_idx,
        "rel_logits": rel_logits,
        "rel_mask": torch.ones(2, 1, dtype=torch.bool),
        "rel_id_to_classes": [{1: "REL_A", 2: "REL_B"}, {1: "REL_C"}],
        "threshold": 0.1,
        "batch_size": 2,
    }
    if decoder_class is SpanRelexDecoder:
        decode_kwargs["model_output"] = None

    relations = decoder._decode_relations(**decode_kwargs)

    assert [[relation[1] for relation in sample] for sample in relations] == [["REL_B"], ["REL_C"]]


class TestTokenDecoder:
    """Test suite for TokenDecoder class."""

    @pytest.fixture
    def token_config(self):
        """Fixture for token decoder configuration."""
        config = Mock()
        return config

    @pytest.fixture
    def token_inputs(self):
        """Fixture providing inputs for token-based decoding."""
        batch_size = 2
        seq_length = 6
        num_classes = 2

        # Model output: (B, L, C, 3) for [start, end, inside]
        model_output = torch.ones(batch_size, seq_length, num_classes, 3) * -5.0

        # Create a clear span: positions 1-3, class 0
        model_output[0, 1, 0, 0] = 5.0  # Start at position 1
        model_output[0, 1, 0, 2] = 5.0  # Inside at start (required by decoder)
        model_output[0, 3, 0, 1] = 5.0  # End at position 3
        model_output[0, 3, 0, 2] = 5.0  # Inside at end (required by decoder)
        model_output[0, 2, 0, 2] = 5.0  # Inside at position 2 (interior)

        # Another span in second batch: positions 0-1, class 1
        model_output[1, 0, 1, 0] = 5.0  # Start
        model_output[1, 0, 1, 2] = 5.0  # Inside at start
        model_output[1, 1, 1, 1] = 5.0  # End
        model_output[1, 1, 1, 2] = 5.0  # Inside at end

        tokens = [
            ['The', 'quick', 'brown', 'fox', 'jumps', 'high'],
            ['Hello', 'world', 'test', 'sentence', 'here', 'now']
        ]

        id_to_classes = {1: 'PERSON', 2: 'LOCATION'}

        return {
            'model_output': model_output,
            'tokens': tokens,
            'id_to_classes': id_to_classes,
            'batch_size': batch_size
        }

    def test_output_structure(self, token_config, token_inputs):
        """Should return list of lists with correct batch size."""
        decoder = TokenDecoder(token_config)

        result = decoder.decode(
            tokens=token_inputs['tokens'],
            id_to_classes=token_inputs['id_to_classes'],
            model_output=token_inputs['model_output'],
            threshold=0.5
        )

        assert isinstance(result, list)
        assert len(result) == token_inputs['batch_size']
        assert all(isinstance(spans, list) for spans in result)

    def test_span_tuple_format(self, token_config, token_inputs):
        """Should return spans in format (start, end, entity_type, score)."""
        decoder = TokenDecoder(token_config)

        result = decoder.decode(
            tokens=token_inputs['tokens'],
            id_to_classes=token_inputs['id_to_classes'],
            model_output=token_inputs['model_output'],
            threshold=0.5
        )

        for batch_spans in result:
            for span in batch_spans:
                assert isinstance(span, Span)
                assert isinstance(span.start, int)
                assert isinstance(span.end, int)
                assert isinstance(span.entity_type, str)
                assert isinstance(span.score, float)

    def test_matches_start_end_pairs(self, token_config, token_inputs):
        """Should only create spans where start and end match."""
        decoder = TokenDecoder(token_config)

        result = decoder.decode(
            tokens=token_inputs['tokens'],
            id_to_classes=token_inputs['id_to_classes'],
            model_output=token_inputs['model_output'],
            threshold=0.5
        )

        # Should find at least one valid span
        total_spans = sum(len(spans) for spans in result)
        assert total_spans > 0

        # All spans should have end >= start
        for batch_spans in result:
            for span in batch_spans:
                assert span.end >= span.start

    def test_validates_inside_scores(self, token_config):
        """Should filter spans where inside scores are below threshold."""
        decoder = TokenDecoder(token_config)

        batch_size = 1
        seq_length = 5
        num_classes = 1

        model_output = torch.ones(batch_size, seq_length, num_classes, 3) * -5.0

        # Create span 0-2 with low inside score at interior token 1
        model_output[0, 0, 0, 0] = 5.0  # High start
        model_output[0, 2, 0, 1] = 5.0  # High end
        model_output[0, 0, 0, 2] = 5.0  # Inside at start (required by decoder)
        model_output[0, 2, 0, 2] = 5.0  # Inside at end (required by decoder)
        model_output[0, 1, 0, 2] = -5.0  # Low inside score at interior position

        tokens = [['A', 'B', 'C', 'D', 'E']]
        id_to_classes = {1: 'TYPE'}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            threshold=0.5
        )

        # Span should be filtered due to low interior inside score
        assert len(result[0]) == 0

    def test_span_score_is_minimum(self, token_config):
        """Should calculate span score as minimum of start/end/inside."""
        decoder = TokenDecoder(token_config)

        batch_size = 1
        seq_length = 4
        num_classes = 1

        model_output = torch.ones(batch_size, seq_length, num_classes, 3) * -5.0

        # Create span with varying scores (span 0-1)
        model_output[0, 0, 0, 0] = 3.0  # Start: sigmoid(3.0) ≈ 0.95
        model_output[0, 1, 0, 1] = 4.0  # End: sigmoid(4.0) ≈ 0.98
        model_output[0, 0, 0, 2] = 10.0 # Inside at start: ~1.0 (so it won't be the min)
        model_output[0, 1, 0, 2] = 2.0  # Inside at end: sigmoid(2.0) ≈ 0.88 (minimum)

        tokens = [['A', 'B', 'C', 'D']]
        id_to_classes = {1: 'TYPE'}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            threshold=0.5
        )

        # Should have one span
        assert len(result[0]) == 1

        # Score should be approximately the minimum (sigmoid(2.0) ≈ 0.88)
        assert 0.85 < result[0][0].score < 0.92

    def test_handles_empty_predictions(self, token_config):
        """Should handle case with no valid spans."""
        decoder = TokenDecoder(token_config)

        # All low scores
        model_output = torch.ones(1, 3, 2, 3) * -10.0
        tokens = [['A', 'B', 'C']]
        id_to_classes = {1: 'PERSON', 2: 'LOCATION'}

        result = decoder.decode(
            tokens=tokens,
            id_to_classes=id_to_classes,
            model_output=model_output,
            threshold=0.5
        )

        assert len(result) == 1
        assert len(result[0]) == 0

    def test_ragged_per_sample_id_to_classes(self, token_config):
        """Should ignore padded class slots for per-sample mappings of different sizes."""
        decoder = TokenDecoder(token_config)

        model_output = torch.full((2, 2, 2, 3), -10.0)
        model_output[0, 0, 0] = 5.0  # valid class 1 for sample 0
        model_output[1, 1, 0] = 5.0  # valid class 1 for sample 1
        model_output[1, 0, 1] = 10.0  # padded class 2 for sample 1

        result = decoder.decode(
            tokens=[["Alice", "x"], ["y", "Kyiv"]],
            id_to_classes=[{1: "PERSON", 2: "ORG"}, {1: "LOCATION"}],
            model_output=model_output,
            threshold=0.1,
        )

        assert [[(span.start, span.end, span.entity_type) for span in spans] for spans in result] == [
            [(0, 0, "PERSON")],
            [(1, 1, "LOCATION")],
        ]

    def test_ragged_per_sample_id_to_classes_single_item(self, token_config):
        """Should also ignore padded class slots for a single decoded item."""
        decoder = TokenDecoder(token_config)

        model_output = torch.full((1, 2, 3, 3), -10.0)
        model_output[0, 0, 0] = 5.0  # valid class 1
        model_output[0, 1, 2] = 10.0  # padded class 3

        result = decoder.decode(
            tokens=[["Alice", "x"]],
            id_to_classes=[{1: "PERSON"}],
            model_output=model_output,
            threshold=0.1,
        )

        assert [(span.start, span.end, span.entity_type) for span in result[0]] == [(0, 0, "PERSON")]

    def test_per_sample_thresholds(self, token_config, token_inputs):
        """Should apply token-decoder thresholds independently per batch item."""
        decoder = TokenDecoder(token_config)

        result = decoder.decode(
            tokens=token_inputs["tokens"],
            id_to_classes=token_inputs["id_to_classes"],
            model_output=token_inputs["model_output"],
            threshold=[0.5, 0.999],
        )

        assert len(result[0]) > 0
        assert result[1] == []

class TestGreedySearch:
    """Test suite for greedy_search method across decoders."""

    @pytest.fixture
    def basic_decoder(self):
        """Fixture providing a basic decoder instance."""
        config = Mock()
        return SpanDecoder(config)

    def test_removes_lower_scoring_overlaps(self, basic_decoder):
        """Should keep higher-scoring span when overlaps exist."""
        spans = [
            Span(0, 2, 'PERSON', 0.9),
            Span(1, 3, 'ORG', 0.7),  # Overlaps with first span
            Span(5, 7, 'LOCATION', 0.8),
        ]

        result = basic_decoder.greedy_search(spans, flat_ner=True)

        # Should keep first and third (non-overlapping, higher scores)
        assert len(result) == 2
        assert result[0].entity_type == 'PERSON'
        assert result[1].entity_type == 'LOCATION'

    def test_sorts_by_start_position(self, basic_decoder):
        """Should return spans sorted by start position."""
        spans = [
            Span(5, 7, 'LOCATION', 0.9),
            Span(0, 2, 'PERSON', 0.8),
            Span(10, 12, 'ORG', 0.7),
        ]

        result = basic_decoder.greedy_search(spans, flat_ner=True)

        # Should be sorted by start position
        assert result[0].start == 0
        assert result[1].start == 5
        assert result[2].start == 10

    def test_handles_nested_spans(self, basic_decoder):
        """Should allow nested spans when flat_ner=False."""
        spans = [
            Span(0, 5, 'PERSON', 0.9),  # Larger span
            Span(1, 3, 'NAME', 0.8),    # Nested inside
        ]

        result = basic_decoder.greedy_search(spans, flat_ner=False)

        # Both spans should be kept
        assert len(result) == 2

    def test_multi_label_same_position(self, basic_decoder):
        """Should allow multiple labels for same span when multi_label=True."""
        spans = [
            Span(0, 2, 'PERSON', 0.9),
            Span(0, 2, 'DOCTOR', 0.8),  # Same span, different label
        ]

        result = basic_decoder.greedy_search(spans, flat_ner=True, multi_label=True)

        # Both labels should be kept
        assert len(result) == 2

    def test_empty_input(self, basic_decoder):
        """Should handle empty span list."""
        spans = []

        result = basic_decoder.greedy_search(spans, flat_ner=True)

        assert len(result) == 0
        assert isinstance(result, list)


def _decode_relations_reference(rel_idx, rel_logits, rel_mask, threshold,
                                spans, rel_id_to_classes, batch_size):
    """Original triple-nested loop implementation for correctness comparison."""
    relations = [[] for _ in range(batch_size)]
    if rel_idx is None or rel_logits is None:
        return relations
    if rel_mask is None:
        rel_mask = torch.ones(rel_idx[..., 0].shape, dtype=torch.bool,
                              device=rel_idx.device)
    rel_probs = torch.sigmoid(rel_logits)
    for i in range(batch_size):
        rel_id_to_class_i = (rel_id_to_classes[i]
                             if isinstance(rel_id_to_classes, list)
                             else rel_id_to_classes)
        for j in range(rel_idx.size(1)):
            if not rel_mask[i, j]:
                continue
            head_idx = rel_idx[i, j, 0].item()
            tail_idx = rel_idx[i, j, 1].item()
            if head_idx < 0 or tail_idx < 0:
                continue
            if head_idx >= len(spans[i]) or tail_idx >= len(spans[i]):
                continue
            for c, p in enumerate(rel_probs[i, j]):
                prob = p.item()
                if prob <= threshold:
                    continue
                if (c + 1) not in rel_id_to_class_i:
                    continue
                rel_label = rel_id_to_class_i[c + 1]
                relations[i].append((head_idx, rel_label, tail_idx, prob))
    return relations


class TestDecodeRelationsBatch:
    """Correctness tests comparing vectorized _decode_relations_batch against
    the original triple-nested loop reference implementation."""

    @staticmethod
    def _compare(rel_idx, rel_logits, rel_mask, threshold, spans,
                 rel_id_to_classes, batch_size):
        """Run both implementations and assert identical output."""
        ref = _decode_relations_reference(
            rel_idx, rel_logits, rel_mask, threshold,
            spans, rel_id_to_classes, batch_size,
        )
        new = _decode_relations_batch(
            rel_idx, rel_logits, rel_mask, threshold,
            spans, rel_id_to_classes, batch_size,
        )
        assert len(ref) == len(new) == batch_size
        for i in range(batch_size):
            # Sort both lists for order-independent comparison
            ref_sorted = sorted(ref[i])
            new_sorted = sorted(new[i])
            assert len(ref_sorted) == len(new_sorted), (
                f"Sample {i}: ref has {len(ref_sorted)} relations, "
                f"new has {len(new_sorted)}"
            )
            for r, n in zip(ref_sorted, new_sorted):
                assert r[0] == n[0], f"head mismatch: {r} vs {n}"
                assert r[1] == n[1], f"label mismatch: {r} vs {n}"
                assert r[2] == n[2], f"tail mismatch: {r} vs {n}"
                assert abs(r[3] - n[3]) < 1e-6, f"score mismatch: {r} vs {n}"

    def test_basic_batch(self):
        """Basic B=2, R=3, C=2 with valid indices and above-threshold probs."""
        B, R, C = 2, 3, 2
        rel_idx = torch.tensor([
            [[0, 1], [1, 2], [0, 2]],
            [[0, 1], [1, 0], [2, 0]],
        ])
        # Logits chosen so sigmoid > 0.5 for some, < 0.5 for others
        rel_logits = torch.tensor([
            [[2.0, -2.0], [0.5, 1.5], [-1.0, -1.0]],
            [[1.0, 1.0], [-2.0, 2.0], [0.3, -0.3]],
        ])
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [
            [(0, 1, "A", 0.9), (1, 2, "B", 0.8), (2, 3, "C", 0.7)],
            [(0, 1, "X", 0.9), (1, 2, "Y", 0.8), (2, 3, "Z", 0.7)],
        ]
        rel_id_to_classes = {1: "rel_A", 2: "rel_B"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_negative_indices_filtered(self):
        """Relations with negative head or tail indices should be skipped."""
        B, R, C = 1, 4, 1
        rel_idx = torch.tensor([[[0, 1], [-1, 0], [0, -1], [-1, -1]]])
        rel_logits = torch.full((B, R, C), 3.0)  # all above threshold
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [[(0, 1, "A", 0.9), (1, 2, "B", 0.8)]]
        rel_id_to_classes = {1: "rel"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_out_of_bounds_indices_filtered(self):
        """Relations with head/tail beyond span count should be skipped."""
        B, R, C = 1, 3, 1
        rel_idx = torch.tensor([[[0, 1], [0, 5], [10, 0]]])
        rel_logits = torch.full((B, R, C), 3.0)
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [[(0, 1, "A", 0.9), (1, 2, "B", 0.8)]]  # len=2
        rel_id_to_classes = {1: "rel"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_mask_filters_relations(self):
        """Relations with mask=False should be skipped even if above threshold."""
        B, R, C = 1, 3, 1
        rel_idx = torch.tensor([[[0, 1], [0, 1], [0, 1]]])
        rel_logits = torch.full((B, R, C), 3.0)
        rel_mask = torch.tensor([[True, False, True]])
        spans = [[(0, 1, "A", 0.9), (1, 2, "B", 0.8)]]
        rel_id_to_classes = {1: "rel"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_per_sample_class_mappings(self):
        """Each sample can have a different class mapping."""
        B, R, C = 2, 2, 2
        rel_idx = torch.tensor([[[0, 1], [1, 0]], [[0, 1], [1, 0]]])
        rel_logits = torch.full((B, R, C), 2.0)
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [
            [(0, 1, "A", 0.9), (1, 2, "B", 0.8)],
            [(0, 1, "X", 0.9), (1, 2, "Y", 0.8)],
        ]
        # Sample 0 has class 1 only, sample 1 has class 2 only
        rel_id_to_classes = [
            {1: "rel_alpha"},
            {2: "rel_beta"},
        ]
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_unmapped_class_ids_filtered(self):
        """Class IDs not in the mapping should be skipped."""
        B, R, C = 1, 1, 3
        rel_idx = torch.tensor([[[0, 1]]])
        rel_logits = torch.full((B, R, C), 3.0)  # all above threshold
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [[(0, 1, "A", 0.9), (1, 2, "B", 0.8)]]
        # Only map class 2 (c_idx=1 -> c+1=2), so c_idx=0 and c_idx=2 are skipped
        rel_id_to_classes = {2: "rel_only"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_threshold_boundary(self):
        """Scores exactly at threshold should be excluded (> not >=)."""
        B, R, C = 1, 1, 1
        # sigmoid(0.0) = 0.5 exactly
        rel_idx = torch.tensor([[[0, 1]]])
        rel_logits = torch.tensor([[[0.0]]])
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [[(0, 1, "A", 0.9), (1, 2, "B", 0.8)]]
        rel_id_to_classes = {1: "rel"}
        # threshold=0.5 -> sigmoid(0)=0.5, should be excluded (> not >=)
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_empty_spans_sample(self):
        """Samples with zero spans should produce no relations."""
        B, R, C = 2, 2, 1
        rel_idx = torch.tensor([[[0, 1], [1, 0]], [[0, 1], [1, 0]]])
        rel_logits = torch.full((B, R, C), 3.0)
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [
            [],  # empty — all indices should be out-of-bounds
            [(0, 1, "A", 0.9), (1, 2, "B", 0.8)],
        ]
        rel_id_to_classes = {1: "rel"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_large_batch(self):
        """Stress test with B=32, R=200, C=20."""
        B, R, C = 32, 200, 20
        torch.manual_seed(42)
        rel_idx = torch.randint(0, 10, (B, R, 2))
        # Sprinkle some negative indices
        rel_idx[rel_idx % 7 == 0] = -1
        rel_logits = torch.randn(B, R, C)
        rel_mask = torch.rand(B, R) > 0.2
        spans = [
            [(s, s + 1, f"ent_{s}", 0.9) for s in range(8)]
            for _ in range(B)
        ]
        rel_id_to_classes = {i: f"rel_{i}" for i in range(1, C + 1)}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_all_below_threshold(self):
        """When all probs are below threshold, should return empty lists."""
        B, R, C = 2, 3, 2
        rel_idx = torch.tensor([
            [[0, 1], [1, 0], [0, 1]],
            [[0, 1], [1, 0], [0, 1]],
        ])
        rel_logits = torch.full((B, R, C), -5.0)  # sigmoid(-5) ~ 0.007
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [
            [(0, 1, "A", 0.9), (1, 2, "B", 0.8)],
            [(0, 1, "X", 0.9), (1, 2, "Y", 0.8)],
        ]
        rel_id_to_classes = {1: "rel_A", 2: "rel_B"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_no_mask_creates_default(self):
        """When rel_mask is None, callers create all-True mask before calling."""
        B, R, C = 1, 2, 1
        rel_idx = torch.tensor([[[0, 1], [1, 0]]])
        rel_logits = torch.full((B, R, C), 2.0)
        # Simulate what callers do: create default mask
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [[(0, 1, "A", 0.9), (1, 2, "B", 0.8)]]
        rel_id_to_classes = {1: "rel"}
        self._compare(rel_idx, rel_logits, rel_mask, 0.5,
                       spans, rel_id_to_classes, B)

    def test_per_sample_thresholds(self):
        """Should apply relation threshold independently per batch item."""
        B, R, C = 2, 1, 1
        rel_idx = torch.tensor([[[0, 1]], [[0, 1]]])
        rel_logits = torch.tensor([[[1.0]], [[1.0]]])
        rel_mask = torch.ones(B, R, dtype=torch.bool)
        spans = [
            [(0, 1, "A", 0.9), (1, 2, "B", 0.8)],
            [(0, 1, "X", 0.9), (1, 2, "Y", 0.8)],
        ]
        rel_id_to_classes = {1: "rel"}

        relations = _decode_relations_batch(
            rel_idx,
            rel_logits,
            rel_mask,
            [0.5, 0.9],
            spans,
            rel_id_to_classes,
            B,
        )

        assert len(relations[0]) == 1
        assert relations[1] == []
