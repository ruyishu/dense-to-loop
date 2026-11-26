import contextlib
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from dense_to_loop.cli import main
from dense_to_loop.model import FixedDepthQwen, generate, generate_batch, log_probabilities
from dense_to_loop.remote import LocalTeacher, RemoteTeacher, serve
from dense_to_loop.train import loss_sum


def tiny(width):
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=16, hidden_size=width, intermediate_size=2 * width,
                                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                       head_dim=width // 2, max_position_embeddings=32, tie_word_embeddings=True))


class CoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)

    def test_first_pass_equals_dense_and_cached_second_pass_equals_full(self):
        base = tiny(16).eval()
        loop = FixedDepthQwen(base, True, ["cpu"]).eval()
        ids = torch.tensor([[1, 4, 5, 6]])
        with torch.no_grad():
            (first, second), _ = loop.states(ids)
            expected = base(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(loop.head(first), expected)
            _, cache = loop.states(ids[:, :-1])
            cached, _ = loop.states(ids[:, -1:], past=cache)
            torch.testing.assert_close(first[:, -1:], cached[0])
            torch.testing.assert_close(second[:, -1:], cached[1])
            changed, _ = loop.states(torch.tensor([[1, 4, 9, 8]]))
            torch.testing.assert_close(second[:, :2], changed[1][:, :2])

    def test_chunked_kl_matches_full_kl_and_trains_updater(self):
        loop = FixedDepthQwen(tiny(16), True, ["cpu"])
        teacher = FixedDepthQwen(tiny(24), False, ["cpu"]).requires_grad_(False).eval()
        valid = torch.tensor([True] * 14 + [False] * 2)
        prompt, answer = [1, 4, 3], [7, 2, 5]
        full = loss_sum(loop, teacher, prompt, answer, valid, "opd", 3)
        full.backward()
        expected = loop.updater.fuse.weight.grad.detach().clone()
        loop.zero_grad(set_to_none=True)
        chunked = loss_sum(loop, teacher, prompt, answer, valid, "opd", 2)
        chunked.backward()
        torch.testing.assert_close(full, chunked)
        torch.testing.assert_close(loop.updater.fuse.weight.grad, expected)
        self.assertGreater(expected.norm().item(), 0)
        self.assertTrue(torch.isfinite(expected).all())
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        states, _ = loop.states(torch.tensor([[1, 4]]))
        mixed = log_probabilities(loop.head, states, valid).exp()
        torch.testing.assert_close(mixed.sum(-1), torch.ones_like(mixed[..., 0]))

    def test_remote_teacher_matches_local_teacher(self):
        loop = FixedDepthQwen(tiny(16), True, ["cpu"])
        teacher = FixedDepthQwen(tiny(24), False, ["cpu"]).requires_grad_(False).eval()
        valid = torch.tensor([True] * 14 + [False] * 2)
        prompt, answer = [1, 4, 3], [7, 2, 5]
        local = loss_sum(loop, teacher, prompt, answer, valid, "opd", 2).detach()

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        thread = threading.Thread(target=serve, args=(LocalTeacher(teacher, valid), 16, "127.0.0.1", port),
                                  daemon=True)
        thread.start()
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        remote = loss_sum(loop, RemoteTeacher(f"http://127.0.0.1:{port}", 16), prompt, answer, valid, "opd", 2)
        torch.testing.assert_close(local, remote.detach())

    def test_cli_conversion_online_steps_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student, teacher = root / "student", root / "teacher"
            vocab = {"[UNK]": 0, "[END]": 1, "What": 2, "is": 3, "2": 4, "?": 5, "4": 6}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[END]")
            tokenizer.chat_template = "{% for item in messages %}{{ item.content }}{% endfor %}"
            for width, path in [(16, student), (24, teacher)]:
                tiny(width).save_pretrained(path)
                tokenizer.save_pretrained(path)
            data = root / "math.jsonl"
            data.write_text('{"id": "1", "prompt": "What is 2+2?", "answer": "4", "response": "4"}\n')
            init, run = root / "init.pt", root / "opd"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["convert", "--hardware", "cpu", "--student", str(student), "--teacher", str(teacher), "--output", str(init)])
                args = ["train", "--hardware", "cpu", "--mode", "opd", "--data", str(data), "--output", str(run),
                        "--tokens-per-step", "3", "--max-new", "2", "--chunk", "1", "--log-rollouts"]
                main(args + ["--budget", "3", "--init", str(init)])
                main(args + ["--budget", "6", "--resume"])
                for mode in ("sft", "offline-kd"):
                    main(args + ["--mode", mode, "--output", str(root / mode), "--budget", "3", "--init", str(init)])
            start = torch.load(init, weights_only=True)
            end = torch.load(run / "last.pt", weights_only=True)
            self.assertEqual((end["tokens"], end["step"]), (6, 2))
            self.assertFalse(torch.equal(start["updater"]["fuse.weight"], end["model"]["updater.fuse.weight"]))
            log = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all(x["updater_grad_norm_sum"] > 0 for x in log))
            for mode in ("sft", "offline-kd"):
                self.assertTrue((root / mode / "last.pt").is_file())

    def test_batched_generation_matches_single_sequence(self):
        loop = FixedDepthQwen(tiny(16), True, ["cpu"]).eval()
        valid = torch.tensor([True] * 14 + [False] * 2)
        eos = {1}
        prompts = [[2, 3, 4], [2, 5, 6, 7, 8], [2, 9]]
        for depth in (1, 2):
            expected = [generate(loop, p, valid, eos, 6, temperature=0.0, depth=depth) for p in prompts]
            batched = generate_batch(loop, prompts, valid, eos, 6, temperature=0.0, depth=depth, pad_id=0)
            self.assertEqual(batched, expected)

    def test_rkl_matches_chunked_and_batched_opd_runs(self):
        loop = FixedDepthQwen(tiny(16), True, ["cpu"])
        teacher = FixedDepthQwen(tiny(24), False, ["cpu"]).requires_grad_(False).eval()
        valid = torch.tensor([True] * 14 + [False] * 2)
        prompt, answer = [1, 4, 3], [7, 2, 5]
        full = loss_sum(loop, teacher, prompt, answer, valid, "opd", 3, kl="rkl")
        full.backward()
        expected = loop.updater.fuse.weight.grad.detach().clone()
        loop.zero_grad(set_to_none=True)
        chunked = loss_sum(loop, teacher, prompt, answer, valid, "opd", 2, kl="rkl")
        chunked.backward()
        torch.testing.assert_close(full, chunked)
        torch.testing.assert_close(loop.updater.fuse.weight.grad, expected)
        self.assertGreater(expected.norm().item(), 0)
        self.assertTrue(torch.isfinite(expected).all())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student, teacher_dir = root / "student", root / "teacher"
            vocab = {"[UNK]": 0, "[END]": 1, "What": 2, "is": 3, "2": 4, "?": 5, "4": 6}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[END]")
            tokenizer.chat_template = "{% for item in messages %}{{ item.content }}{% endfor %}"
            for width, path in [(16, student), (24, teacher_dir)]:
                tiny(width).save_pretrained(path)
                tokenizer.save_pretrained(path)
            data = root / "math.jsonl"
            data.write_text('{"id": "1", "prompt": "What is 2?", "answer": "4", "response": "4"}\n'
                            '{"id": "2", "prompt": "What is ?", "answer": "4", "response": "4"}\n')
            init = root / "init.pt"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["convert", "--hardware", "cpu", "--student", str(student), "--teacher", str(teacher_dir), "--output", str(init)])
                main(["train", "--hardware", "cpu", "--mode", "opd", "--kl", "rkl", "--rollout-batch", "2",
                      "--data", str(data), "--output", str(root / "opd-rkl"), "--tokens-per-step", "4",
                      "--max-new", "2", "--chunk", "1", "--log-rollouts", "--budget", "4", "--init", str(init)])
                main(["train", "--hardware", "cpu", "--mode", "sft", "--data", str(data), "--output", str(root / "sft-eos"),
                      "--tokens-per-step", "4", "--max-new", "3", "--chunk", "1", "--log-rollouts",
                      "--budget", "4", "--init", str(init)])
                main(["train", "--hardware", "cpu", "--mode", "opd", "--kl", "rkl", "--rollout-batch", "2",
                      "--data", str(data), "--output", str(root / "warm-opd"), "--tokens-per-step", "4",
                      "--max-new", "2", "--chunk", "1", "--budget", "4", "--init", str(root / "sft-eos" / "last.pt")])
            rollout = json.loads((root / "sft-eos" / "rollouts.jsonl").read_text().splitlines()[0])
            self.assertEqual(rollout["answer_ids"][-1], 1)
            self.assertTrue((root / "warm-opd" / "last.pt").is_file())

    def test_residual_updater_and_per_depth_loss(self):
        loop = FixedDepthQwen(tiny(16), True, ["cpu"], residual_updater=True)
        self.assertIsNotNone(loop.updater.mix)
        zero_loop = FixedDepthQwen(tiny(16), True, ["cpu"], residual_updater=True, init_gate=0.0)
        self.assertTrue(torch.all(zero_loop.updater.mix == 0))
        ids = torch.tensor([[1, 4, 5, 6]])
        with torch.no_grad():
            (_, second), _ = zero_loop.states(ids)
            self.assertTrue(torch.isfinite(second).all())
        teacher = FixedDepthQwen(tiny(24), False, ["cpu"]).requires_grad_(False).eval()
        valid = torch.tensor([True] * 14 + [False] * 2)
        prompt, answer = [1, 4, 3], [7, 2, 5]
        full = loss_sum(loop, teacher, prompt, answer, valid, "opd", 3, per_depth_loss=True)
        full.backward()
        expected_mix_grad = loop.updater.mix.grad.detach().clone()
        loop.zero_grad(set_to_none=True)
        chunked = loss_sum(loop, teacher, prompt, answer, valid, "opd", 2, per_depth_loss=True)
        chunked.backward()
        torch.testing.assert_close(full, chunked)
        torch.testing.assert_close(loop.updater.mix.grad, expected_mix_grad)
        self.assertGreater(expected_mix_grad.norm().item(), 0)
        zero_loss = loss_sum(zero_loop, teacher, prompt, answer, valid, "opd", 3, per_depth_loss=True)
        zero_loss.backward()
        self.assertGreater(zero_loop.updater.mix.grad.norm().item(), 0)

    def test_milestones_and_updater_lr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student, teacher_dir = root / "student", root / "teacher"
            vocab = {"[UNK]": 0, "[END]": 1, "What": 2, "is": 3, "2": 4, "?": 5, "4": 6}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[END]")
            tokenizer.chat_template = "{% for item in messages %}{{ item.content }}{% endfor %}"
            for width, path in [(16, student), (24, teacher_dir)]:
                tiny(width).save_pretrained(path)
                tokenizer.save_pretrained(path)
            data = root / "math.jsonl"
            data.write_text('{"id": "1", "prompt": "What is 2?", "answer": "4", "response": "4"}\n')
            init, run = root / "init.pt", root / "res-run"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["convert", "--hardware", "cpu", "--student", str(student), "--teacher", str(teacher_dir),
                      "--residual-updater", "--output", str(init)])
                args = ["train", "--hardware", "cpu", "--mode", "opd", "--data", str(data), "--output", str(run),
                        "--tokens-per-step", "3", "--max-new", "2", "--chunk", "1", "--lr", "1e-5",
                        "--updater-lr", "1e-3", "--per-depth-loss", "--save-milestones", "3", "6"]
                main(args + ["--budget", "3", "--init", str(init)])
                main(args + ["--budget", "6", "--resume"])
                main(["train", "--hardware", "cpu", "--mode", "opd", "--data", str(data), "--output", str(root / "warm"),
                      "--tokens-per-step", "3", "--max-new", "2", "--chunk", "1", "--budget", "3",
                      "--init", str(run / "ckpt-3.pt")])
            ckpt3 = torch.load(run / "ckpt-3.pt", weights_only=True)
            ckpt6 = torch.load(run / "ckpt-6.pt", weights_only=True)
            self.assertIn("model", ckpt3)
            self.assertNotIn("optimizer", ckpt3)
            self.assertEqual((ckpt3["tokens"], ckpt6["tokens"]), (3, 6))
            rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertIn("updater_mix_mean", rows[-1])
            self.assertTrue((root / "warm" / "last.pt").is_file())

    def test_partial_loop_no_double_self_readout_last_and_keep_layers(self):
        base = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=32,
            tie_word_embeddings=True,
        )).eval()
        loop = FixedDepthQwen(
            base, True, ["cpu"], residual_updater=True, init_gate=0.0,
            loop_start=1, no_double_self=True, readout="last", keep_layers=[0, 1, 3],
        ).eval()
        self.assertEqual(len(loop.backbone.model.layers), 3)
        ids = torch.tensor([[1, 4, 5, 6]])
        with torch.no_grad():
            (first, second), _ = loop.states(ids)
            torch.testing.assert_close(first, second)
            _, cache = loop.states(ids[:, :-1])
            cached, _ = loop.states(ids[:, -1:], past=cache)
            torch.testing.assert_close(first[:, -1:], cached[0])
            torch.testing.assert_close(second[:, -1:], cached[1])
            valid = torch.tensor([True] * 14 + [False] * 2)
            prompts = [[2, 3, 4], [2, 5, 6, 7, 8]]
            expected = [generate(loop, p, valid, {1}, 5, temperature=0.0, depth=2) for p in prompts]
            batched = generate_batch(loop, prompts, valid, {1}, 5, temperature=0.0, depth=2, pad_id=0)
            self.assertEqual(batched, expected)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student, teacher_dir = root / "student", root / "teacher"
            vocab = {"[UNK]": 0, "[END]": 1, "What": 2, "is": 3, "2": 4, "?": 5, "4": 6}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[END]")
            tokenizer.chat_template = "{% for item in messages %}{{ item.content }}{% endfor %}"
            for width, path in [(16, student), (24, teacher_dir)]:
                Qwen3ForCausalLM(Qwen3Config(
                    vocab_size=16, hidden_size=width, intermediate_size=2 * width, num_hidden_layers=4,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=width // 2,
                    max_position_embeddings=32, tie_word_embeddings=True,
                )).save_pretrained(path)
                tokenizer.save_pretrained(path)
            data = root / "math.jsonl"
            data.write_text('{"id": "1", "prompt": "What is 2?", "answer": "4", "response": "4"}\n')
            init = root / "p-init.pt"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["convert", "--hardware", "cpu", "--student", str(student), "--teacher", str(teacher_dir),
                      "--keep-layers", "0,1,3", "--loop-start", "1", "--no-double-self", "--readout", "last",
                      "--residual-updater", "--init-gate", "0.0", "--output", str(init)])
                main(["train", "--hardware", "cpu", "--mode", "opd", "--data", str(data), "--output", str(root / "p-run"),
                      "--tokens-per-step", "3", "--max-new", "2", "--chunk", "1", "--lr", "1e-4", "--lr-schedule", "cosine",
                      "--per-depth-loss", "--budget", "3", "--init", str(init)])
                main(["train", "--hardware", "cpu", "--mode", "opd", "--data", str(data), "--output", str(root / "p-run"),
                      "--tokens-per-step", "3", "--max-new", "2", "--chunk", "1", "--lr", "1e-4", "--lr-schedule", "cosine",
                      "--per-depth-loss", "--budget", "6", "--resume"])
                main(["train", "--hardware", "cpu", "--dense", "--keep-layers", "0,1,3", "--student", str(student),
                      "--teacher", str(teacher_dir), "--mode", "sft", "--data", str(data),
                      "--output", str(root / "p-dense"), "--tokens-per-step", "3", "--max-new", "2",
                      "--chunk", "1", "--budget", "3"])
            ckpt = torch.load(root / "p-run" / "last.pt", weights_only=True)
            self.assertEqual(ckpt["config"]["keep_layers"], [0, 1, 3])
            self.assertEqual(ckpt["config"]["loop_start"], 1)
            self.assertTrue(ckpt["config"]["no_double_self"])
            self.assertEqual(ckpt["config"]["readout"], "last")
            self.assertEqual(ckpt["config"]["lr_schedule"], "cosine")
            self.assertTrue((root / "p-dense" / "last.pt").is_file())

    def test_cross_layer_kv_map_with_loop_and_cli(self):
        base = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=32,
            tie_word_embeddings=True,
        )).eval()
        kv_map = [0, 0, 2, 2]  # 50% KV cache: 2 slots instead of 4
        loop = FixedDepthQwen(
            base, True, ["cpu"], residual_updater=True, init_gate=0.0,
            loop_start=2, no_double_self=True, readout="last", kv_map=kv_map,
        ).eval()
        ids = torch.tensor([[1, 4, 5, 6]])
        with torch.no_grad():
            (first, second), past = loop.states(ids)
            self.assertEqual(len(past), 2)
            torch.testing.assert_close(first, second)
            _, cache = loop.states(ids[:, :-1])
            cached, _ = loop.states(ids[:, -1:], past=cache)
            torch.testing.assert_close(first[:, -1:], cached[0])
            torch.testing.assert_close(second[:, -1:], cached[1])
            valid = torch.tensor([True] * 14 + [False] * 2)
            prompts = [[2, 3, 4], [2, 5, 6, 7, 8]]
            expected = [generate(loop, p, valid, {1}, 5, temperature=0.0, depth=2) for p in prompts]
            batched = generate_batch(loop, prompts, valid, {1}, 5, temperature=0.0, depth=2, pad_id=0)
            self.assertEqual(batched, expected)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student, teacher_dir = root / "student", root / "teacher"
            vocab = {"[UNK]": 0, "[END]": 1, "What": 2, "is": 3, "2": 4, "?": 5, "4": 6}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[END]")
            tokenizer.chat_template = "{% for item in messages %}{{ item.content }}{% endfor %}"
            for width, path in [(16, student), (24, teacher_dir)]:
                Qwen3ForCausalLM(Qwen3Config(
                    vocab_size=16, hidden_size=width, intermediate_size=2 * width, num_hidden_layers=4,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=width // 2,
                    max_position_embeddings=32, tie_word_embeddings=True,
                )).save_pretrained(path)
                tokenizer.save_pretrained(path)
            data = root / "math.jsonl"
            data.write_text('{"id": "1", "prompt": "What is 2?", "answer": "4", "response": "4"}\n')
            init = root / "kv-init.pt"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["convert", "--hardware", "cpu", "--student", str(student), "--teacher", str(teacher_dir),
                      "--kv-map", "0,0,2,2", "--loop-start", "2", "--no-double-self", "--readout", "last",
                      "--residual-updater", "--init-gate", "0.02", "--output", str(init)])
                main(["train", "--hardware", "cpu", "--mode", "opd", "--data", str(data), "--output", str(root / "kv-loop"),
                      "--tokens-per-step", "3", "--max-new", "2", "--chunk", "1", "--lr", "1e-4",
                      "--per-depth-loss", "--budget", "3", "--init", str(init)])
                main(["train", "--hardware", "cpu", "--dense", "--kv-map", "0,0,2,2", "--student", str(student),
                      "--teacher", str(teacher_dir), "--mode", "opd", "--data", str(data),
                      "--output", str(root / "kv-dense"), "--tokens-per-step", "3", "--max-new", "2",
                      "--chunk", "1", "--budget", "3"])
            ckpt = torch.load(root / "kv-loop" / "last.pt", weights_only=True)
            self.assertEqual(ckpt["config"]["kv_map"], [0, 0, 2, 2])
            self.assertTrue((root / "kv-dense" / "last.pt").is_file())


if __name__ == "__main__":
    unittest.main()
