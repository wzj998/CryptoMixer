import unittest

import torch
import torchmetrics

import mylab.trainer


class TrainerMetricInputTest(unittest.TestCase):
    def test_binary_metrics_use_positive_class_probability(self) -> None:
        logits = torch.tensor(
            [
                [0.0, 3.0],
                [3.0, 0.0],
                [3.0, 0.0],
                [3.0, 0.0],
            ]
        )
        one_hot_labels = torch.tensor(
            [
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ]
        )
        metrics = {
            "precision": torchmetrics.classification.BinaryPrecision(),
            "recall": torchmetrics.classification.BinaryRecall(),
            "f1": torchmetrics.classification.BinaryF1Score(),
        }

        scores, targets = mylab.trainer._metric_inputs(
            logits,
            one_hot_labels,
            metrics,
        )

        self.assertEqual(tuple(scores.shape), (4,))
        self.assertTrue(
            torch.allclose(
                scores,
                torch.softmax(logits, dim=1)[:, 1],
            )
        )
        self.assertEqual(targets.tolist(), [1, 1, 1, 0])
        self.assertAlmostEqual(
            float(metrics["precision"](scores, targets)),
            1.0,
        )
        self.assertAlmostEqual(
            float(metrics["recall"](scores, targets)),
            1.0 / 3.0,
        )
        self.assertAlmostEqual(
            float(metrics["f1"](scores, targets)),
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
