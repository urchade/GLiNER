import os
from typing import List, Hashable

os.environ["TOKENIZERS_PARALLELISM"] = "true"

from datasets import Dataset, load_dataset

from gliner import GLiNER

from .base import GLiNERBasePipeline


class GLiNERRelationExtractor(GLiNERBasePipeline):
    """
    A class to use GLiNER for relation extraction inference and evaluation.

    Attributes:
        device (str): Device to run the model on, e.g., 'cuda:0' or 'cpu'.
        model (GLiNER): Loaded GLiNER model instance.
        prompt (str): Template prompt for relation extraction.

    Methods:
        process_predictions(predictions):
            Processes model predictions to extract the most likely labels.
        prepare_texts(texts, labels):
            Creates relation extraction prompts for each input text.
        __call__(texts, labels, threshold=0.5):
            Runs the model on the given texts and returns predicted labels.
        evaluate(dataset_id, labels=None, threshold=0.5, max_examples=-1):
            Evaluates the model on a dataset and computes F1 scores.
    """

    prompt = "Extract relationships between entities from the text: "

    def __init__(
        self,
        model_id: str | None = None,
        model: GLiNER | None = None,
        device: str = "cuda:0",
        ner_threshold: float = 0.5,
        rel_threshold: float = 0.5,
        return_index: bool = False,
        prompt: str | None = None,
    ):
        """
        Initializes the GLiNERRelationExtractor.

        Args:
            model_id (str, optional): Identifier for the model to be loaded. Defaults to None.
            model (GLiNER, optional): Preloaded GLiNER model. Defaults to None.
            device (str, optional): Device to run the model on ('cpu' or 'cuda:X'). Defaults to 'cuda:0'.
            ner_threshold (float, optional): Named Entity Recognition threshold to use. Defaults to 0.5.
            rel_threshold (float, optional): Relation Extraction threshold to use. Defaults to 0.5.
            return_index (bool): Whether return indices or not.
            prompt (str, optional): Template prompt for question-answering.
        """
        # Use the provided prompt or default to the class-level prompt
        prompt = prompt if prompt is not None else self.prompt
        self.return_index = return_index
        self.ner_threshold = ner_threshold
        self.rel_threshold = rel_threshold
        super().__init__(model_id=model_id, model=model, prompt=prompt, device=device)

    def prepare_texts(self, texts: List[str], **kwargs):
        """
        Prepares prompts for relation extraction to texts.

        Args:
            texts (list): List of input texts.
            **kwargs: Additional keyword arguments.

        Returns:
            list: List of formatted prompts.
        """
        prompts = []

        for text in texts:
            prompt = f"{self.prompt} \n {text}"
            prompts.append(prompt)
        return prompts

    def prepare_source_relation(self, ner_predictions: List[dict], relations: List[str]):
        relation_labels = []
        for prediction in ner_predictions:
            curr_labels = []
            unique_entities = {ent["text"] for ent in prediction}
            for relation in relations:
                for ent in unique_entities:
                    curr_labels.append(f"{ent} <> {relation}")
            relation_labels.append(curr_labels)
        return relation_labels

    def process_predictions(self, predictions, **kwargs):
        r"""Processes predictions to extract relations.

        If return_index=True, shifts any start/end by the exact number of characters prepended
        (prompt + " \\n ") so they align against the bare `text`.
        """
        batch_predicted_relations = []
        # account for prompt + space + newline + space
        shift = len(self.prompt) + len(" \n ")

        for prediction in predictions:
            curr_relations = []
            for target in prediction:
                if target.get("start", shift) < shift:  # match inside the prompt
                    continue

                source, rel_label = target["label"].split("<>")
                rel = {
                    "source": source.strip(),
                    "relation": rel_label.strip(),
                    "target": target["text"].strip(),
                    "score": target["score"],
                }

                if self.return_index:
                    raw_start = target.get("start")
                    raw_end = target.get("end")
                    # subtract the exact prefix length
                    if raw_start is not None:
                        rel["start"] = raw_start - shift
                    if raw_end is not None:
                        rel["end"] = raw_end - shift

                curr_relations.append(rel)

            batch_predicted_relations.append(curr_relations)

        return batch_predicted_relations

    def __call__(
        self,
        texts: str | List[str],
        relations: List[str] | None = None,
        entities: List[str] = ["named entity"],
        relation_labels: List[List[str]] | None = None,
        ner_threshold: float | None = None,
        rel_threshold: float | None = None,
        batch_size: int = 8,
        threshold: float | None = None,
        **kwargs,
    ):
        """
        Extracts relations from the texts.

        Args:
            texts (str|list): Input text or list of texts.
            relations (list, optional): Relation types. Needed if `relation_labels` is not given.
            entities (list): Entity types for the entity recognition step.
            relation_labels (list, optional): Per text "entity <> relation" labels. Skips entity recognition.
            ner_threshold (float, optional): Entity threshold. Defaults to `threshold`, then to the constructor value.
            rel_threshold (float, optional): Relation threshold. Defaults to `threshold`, then to the constructor value.
            batch_size (int): Batch size for processing. Defaults to 8.
            threshold (float, optional): Threshold for both steps.
            **kwargs: Additional keyword arguments.

        Returns:
            list: List of relations for each text.
        """
        if ner_threshold is None:
            ner_threshold = self.ner_threshold if threshold is None else threshold
        if rel_threshold is None:
            rel_threshold = self.rel_threshold if threshold is None else threshold

        if isinstance(texts, str):
            texts = [texts]

        prompts = self.prepare_texts(texts, **kwargs)

        if relation_labels is None:
            # ner
            ner_predictions = self._run_model(texts, entities, threshold=ner_threshold, batch_size=batch_size)
            # rex
            relation_labels = self.prepare_source_relation(ner_predictions, relations)

        predictions = self._run_model(prompts, relation_labels, threshold=rel_threshold, batch_size=batch_size)

        results = self.process_predictions(predictions, **kwargs)

        return results

    def evaluate(
        self,
        dataset_id: str | None = None,
        dataset: Dataset | None = None,
        labels: List[str] | None = None,
        threshold: float = 0.5,
        max_examples: float = -1,
    ):
        """
        Evaluates the model on a specified dataset and computes evaluation metrics.

        Args:
            dataset_id (str, optional): Identifier for the dataset to load (e.g., from Hugging Face datasets).
            dataset (Dataset, optional): A pre-loaded dataset to evaluate. If provided, `dataset_id` is ignored.
            labels (list, optional): List of target labels to consider for relation extraction. Defaults to None.
            threshold (float): Confidence threshold for predictions. Defaults to 0.5.
            max_examples (int): Maximum number of examples to evaluate. Defaults to -1 (use all available examples).

        Returns:
            dict: A dictionary containing evaluation metrics such as F1 scores.

        Raises:
            ValueError: If neither `dataset_id` nor `dataset` is provided.
        """
        raise NotImplementedError("Currently `evaluate` method is not implemented.")


class GLiNERDocREDEvaluator(GLiNERRelationExtractor):
    """
    Evaluator class for document-level relation extraction tasks using the GLiNER framework.

    This class includes methods for preparing datasets, processing predictions, computing F1 scores,
    and evaluating the model's performance on document-level relation extraction tasks such as DocRED.
    """

    def prepare_dataset(
        self, raw_data: Dataset, text_column="sents", rel_column="labels", *args, relation_types=None, **kwargs
    ):
        """
        Prepares the dataset for evaluation by extracting labeled relations and corresponding text.

        Args:
            raw_data (Dataset): A list of raw dataset examples where each example contains sentences,
                            entity mentions, and relation annotations.
            text_column (str, optional): Column name in the dataset containing sentences. Defaults to 'sents'.
            rel_column (str, optional): Column name in the dataset containing relation labels. Defaults to 'labels'.
            relation_types (list of str, optional): Keep only annotations with these relation names.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            tuple: A tuple containing:
                - texts_by_line (list of str): Flattened and concatenated text for each document.
                - grouped_labels (list of list of str): Grouped relation labels for each document.
                - true_labels (list of str): True relation labels in "source <> relation <> target" format.
        """
        grouped_labels = []
        true_labels = []
        texts_by_line = []
        allowed = set(relation_types) if relation_types is not None else None

        for item in raw_data:
            vertex_set = item.get("vertexSet")
            sents = item.get(text_column, [])
            labels = item.get(rel_column, [])

            current_labels = []

            for head_id, tail_id, relation in zip(
                labels["head"], labels["tail"], labels["relation_text"], strict=False
            ):
                if allowed is not None and relation not in allowed:
                    continue
                current_index = 0
                head_data = None
                tail_data = None

                for current_index, sublist in enumerate(vertex_set):
                    if current_index == head_id:
                        head_data = sublist

                for current_index, sublist in enumerate(vertex_set):
                    if current_index == tail_id:
                        tail_data = sublist

                head_name = head_data[0]["name"] if head_data else None
                tail_name = tail_data[0]["name"] if tail_data else None

                true_labels.append(f"{head_name} <> {relation} <> {tail_name}")
                current_labels.append(f"{head_name} <> {relation}")

            # A filtered document with no queries contributes neither predictions nor gold triples.
            if allowed is not None and not current_labels:
                continue
            grouped_labels.append(current_labels)
            result = " ".join(string for sublist in sents for string in sublist)
            texts_by_line.append(result)

        return texts_by_line, grouped_labels, true_labels

    def process_results(self, predictions: List[dict]):
        """
        Processes model predictions into the standard "source <> relation <> target" format.

        Args:
            predictions (list of dict): List of prediction dictionaries containing 'source', 'relation', and 'target'.

        Returns:
            list of str: Processed predictions in "source <> relation <> target" format.
        """
        preds = []
        preds = []
        for predict in predictions:
            for pred_ in predict:
                result = f"{pred_['source']} <> {pred_['relation']} <> {pred_['target']}"
                preds.append(result)
        return preds

    def compute_f_score(self, predicts: List[Hashable], true_labels: List[Hashable]):
        """
        Computes precision, recall, F1 score, and other metrics for the relation extraction task.

        Args:
            predicts (list): Predicted relations, such as "source <> relation <> target" strings. Items are
                compared as a set, so include the document index to score several documents.
            true_labels (list): True relations in the same format as `predicts`.

        Returns:
            tuple: A tuple containing:
                - precision (float): Precision of predictions.
                - recall (float): Recall of predictions.
                - f1 (float): F1 score of predictions.
                - tp (int): Number of true positives.
                - fp (int): Number of false positives.
                - fn (int): Number of false negatives.
        """
        true_set = set(true_labels)
        pred_set = set(predicts)

        tp = len(true_set.intersection(pred_set))
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true positives": tp,
            "false positives": fp,
            "false negatives": fn,
        }

    def evaluate(
        self,
        dataset_id: str = "thunlp/docred",
        dataset: Dataset | None = None,
        labels: List[str] | None = None,
        threshold: float = 0.5,
        max_examples: int = -1,
    ):
        """
        Evaluates the model on a specified dataset and computes evaluation metrics.

        Args:
            dataset_id (str, optional): Identifier for the dataset to load (e.g., from Hugging Face datasets).
            dataset (Dataset, optional): A pre-loaded dataset to evaluate. If provided, `dataset_id` is ignored.
            labels (list, optional): List of target relation labels to consider. Defaults to None (use all).
            threshold (float): Confidence threshold for predictions. Defaults to 0.5.
            max_examples (int): Maximum number of examples to evaluate. Defaults to -1 (use all available examples).

        Returns:
            tuple: Evaluation metrics including precision, recall, F1 score, true positives, false positives,
                   and false negatives.

        Raises:
            ValueError: If neither `dataset_id` nor `dataset` is provided.
        """
        if not dataset and not dataset_id:
            raise ValueError("Either `dataset` or `dataset_id` must be provided.")

        # Load the dataset if not provided
        if not dataset:
            dataset = load_dataset(dataset_id, split="validation")

        if not isinstance(dataset, Dataset):
            dataset = dataset["validation"]

        if max_examples > 0:
            dataset = dataset.shuffle().select(range(min(len(dataset), max_examples)))

        test_texts, prompts, true_labels = self.prepare_dataset(dataset, relation_types=labels)
        if not test_texts:
            return self.compute_f_score([], [])
        predictions = self(test_texts, relation_labels=prompts, rel_threshold=threshold)

        # A triple counts once per document. Each prompt corresponds to one gold triple.
        label_docs = [doc for doc, doc_labels in enumerate(prompts) for _ in doc_labels]
        true_triples = list(zip(label_docs, true_labels, strict=True))
        preds = [(doc, triple) for doc, pred in enumerate(predictions) for triple in self.process_results([pred])]
        return self.compute_f_score(preds, true_triples)
