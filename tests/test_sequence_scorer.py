# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import unittest

import torch

from fairseq.sequence_scorer import SequenceScorer

import tests.utils as test_utils


class TestSequenceScorer(unittest.TestCase):

    def test_sequence_scorer(self):
        # construct dummy dictionary
        d = test_utils.dummy_dictionary(vocab_size=2)
        self.assertEqual(d.pad(), 1)
        self.assertEqual(d.eos(), 2)
        self.assertEqual(d.unk(), 3)
        eos = d.eos()
        w1 = 4
        w2 = 5

        # construct dataloader
        data = [
            {
                'source': torch.LongTensor([w1, w2, eos]),
                'target': torch.LongTensor([w1, w2, w1, eos]),
            },
            {
                'source': torch.LongTensor([w2, eos]),
                'target': torch.LongTensor([w2, w1, eos]),
            },
            {
                'source': torch.LongTensor([w2, eos]),
                'target': torch.LongTensor([w2, eos]),
            },
        ]
        data_itr = test_utils.dummy_dataloader(data)

        # specify expected output probabilities
        args = argparse.Namespace()
        unk = 0.
        args.beam_probs = [
            # step 0:
            torch.FloatTensor([
                # eos      w1   w2
                [0.0, unk, 0.6, 0.4],  # sentence 1
                [0.0, unk, 0.4, 0.6],  # sentence 2
                [0.0, unk, 0.7, 0.3],  # sentence 3
            ]),
            # step 1:
            torch.FloatTensor([
                # eos      w1   w2
                [0.0, unk, 0.2, 0.7],  # sentence 1
                [0.0, unk, 0.8, 0.2],  # sentence 2
                [0.7, unk, 0.1, 0.2],  # sentence 3
            ]),
            # step 2:
            torch.FloatTensor([
                # eos       w1    w2
                [0.10, unk, 0.50, 0.4],  # sentence 1
                [0.15, unk, 0.15, 0.7],  # sentence 2
                [0.00, unk, 0.00, 0.0],  # sentence 3
            ]),
            # step 3:
            torch.FloatTensor([
                # eos      w1    w2
                [0.9, unk, 0.05, 0.05],  # sentence 1
                [0.0, unk, 0.00, 0.0],  # sentence 2
                [0.0, unk, 0.00, 0.0],  # sentence 3
            ]),
        ]
        expected_scores = [
            [0.6, 0.7, 0.5, 0.9],  # sentence 1
            [0.6, 0.8, 0.15],  # sentence 2
            [0.3, 0.7],  # sentence 3
        ]

        task = test_utils.TestTranslationTask.setup_task(args, d, d)
        model = task.build_model(args)
        scorer = SequenceScorer(task.target_dictionary)
        for sample in data_itr:
            hypos = task.inference_step(scorer, [model], sample)
            for id, hypos_id in zip(sample['id'].tolist(), hypos):
                self.assertHypoTokens(hypos_id[0], data[id]['target'])
                self.assertHypoScore(hypos_id[0], expected_scores[id])

    def assertHypoTokens(self, hypo, tokens):
        self.assertTensorEqual(hypo['tokens'], torch.LongTensor(tokens))

    def assertHypoScore(self, hypo, pos_probs, normalized=True, lenpen=1.):
        pos_scores = torch.FloatTensor(pos_probs).log()
        self.assertAlmostEqual(hypo['positional_scores'], pos_scores)
        self.assertEqual(pos_scores.numel(), hypo['tokens'].numel())
        score = pos_scores.sum()
        if normalized:
            score /= pos_scores.numel()**lenpen
        self.assertLess(abs(score - hypo['score']), 1e-6)

    def assertAlmostEqual(self, t1, t2):
        self.assertEqual(t1.size(), t2.size(), "size mismatch")
        self.assertLess((t1 - t2).abs().max(), 1e-4)

    def assertTensorEqual(self, t1, t2):
        self.assertEqual(t1.size(), t2.size(), "size mismatch")
        self.assertEqual(t1.ne(t2).long().sum(), 0)


class OneMemoryLanguageModel(torch.nn.Module):
    """A stand-in language model whose embedding dimension is the number of dictionary symbols,
    with an identity output embedding. It has `NUM_LAYERS` layers only to match the number the
    scorer hard-codes: they are identical and independent, not chained. Each reports a
    feed-forward output from one active memory, which predicts `ffn_token`, and the same
    residual, which predicts `residual_token`."""

    # SequenceScorer hard-codes both.
    NUM_LAYERS = 16
    NUM_MEMORIES = 4096

    ACTIVE_MEMORY_INDEX = 0
    ACTIVE_MEMORY_COEFFICIENT = 1.
    MEMORY_LOGIT = 1.
    # The residual is stronger than the memory.
    RESIDUAL_LOGIT = 2 * ACTIVE_MEMORY_COEFFICIENT * MEMORY_LOGIT

    def __init__(self, num_symbols, ffn_token, residual_token):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList()
        for _ in range(self.NUM_LAYERS):
            layer = torch.nn.Module()
            # Without a bias, the feed-forward output is the sum of the memories alone.
            layer.fc2 = torch.nn.Linear(self.NUM_MEMORIES, num_symbols, bias=False)
            layer.fc2.weight.data.zero_()
            layer.fc2.weight.data[ffn_token, self.ACTIVE_MEMORY_INDEX] = self.MEMORY_LOGIT
            self.decoder.layers.append(layer)
        self.residual = torch.zeros(num_symbols)
        self.residual[residual_token] = self.RESIDUAL_LOGIT

    def forward(self, src_tokens):
        # The keys' activations (`fc1_vals`) and the residual are simulated: no `fc1` or earlier
        # layer computes them from `src_tokens`, which only gives the shapes. Every position gets
        # the same values, as the scorer analyzes one it picks at random.
        bsz, seq_len = src_tokens.shape
        fc1_vals = torch.zeros(seq_len, bsz, self.NUM_MEMORIES)
        fc1_vals[:, :, self.ACTIVE_MEMORY_INDEX] = self.ACTIVE_MEMORY_COEFFICIENT
        residual_vals = self.residual.repeat(seq_len, bsz, 1)
        ffn_vals = [layer.fc2(torch.relu(fc1_vals)) for layer in self.decoder.layers]
        last_layer_output = residual_vals + ffn_vals[-1]
        # Besides the output, return each layer's values in a dictionary, under the keys and in
        # the (sequence, batch, size) shape the scorer expects.
        return last_layer_output.transpose(0, 1), {
            'fc1_vals': [fc1_vals] * self.NUM_LAYERS,
            'ffn_vals': ffn_vals,
            'residual_vals': [residual_vals] * self.NUM_LAYERS,
        }

    # A stand-in for the fairseq method of this name, which the scorer calls to turn a vector into
    # a distribution over tokens.
    def get_normalized_probs(self, net_output, log_probs, sample=None):
        # `net_output` is either the model's `(output, extra)` tuple or vectors under an extra
        # leading dimension, as the scorer wraps them: `[0]` gives the vectors either way. With
        # the identity output embedding, they are the logits.
        logits = net_output[0]
        return torch.log_softmax(logits, dim=-1) if log_probs else torch.softmax(logits, dim=-1)


class TestFfnAgreement(unittest.TestCase):

    # Repro https://github.com/mega002/ff-layers/issues/2 (point 2)
    def test_agreement_is_with_the_ffn_prediction(self):
        d = test_utils.dummy_dictionary(vocab_size=2)
        ffn_token, residual_token = d.index('token_0'), d.index('token_1')
        # len(d) counts fairseq's special symbols besides the two tokens.
        model = OneMemoryLanguageModel(len(d), ffn_token, residual_token)
        sample = {
            'net_input': {'src_tokens': torch.LongTensor([[d.eos(), ffn_token]])},
            'target': torch.LongTensor([[ffn_token, d.pad()]]),
        }

        hypo = SequenceScorer(d, extract_mode='layer').generate([model], sample)[0][0]

        num_layers = OneMemoryLanguageModel.NUM_LAYERS
        self.assertEqual(hypo['ffn_argmax'], [ffn_token] * num_layers,
                         "the FFN should predict its memory's token")
        self.assertEqual(hypo['layer_output_argmax'], [residual_token] * num_layers,
                         "the residual plus the FFN output should predict the residual's token")
        self.assertEqual(hypo['ffn_matching_dims_count'], [1] * num_layers,
                         'the one active memory should count as agreeing')


if __name__ == '__main__':
    unittest.main()
