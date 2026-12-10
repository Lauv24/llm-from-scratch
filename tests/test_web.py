"""The browser demo (docs/js/gpt.js) must be the same model as llm/: same tokens, same predictions.

Runs the JavaScript under Node and compares with PyTorch. Skipped when Node or the trained
model is not available. The browser uses float16 weights, so PyTorch is given the same
float16-rounded weights for the logit check; a second check shows the rounding itself
does not change what the model predicts.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
sys.path.insert(0, ROOT)

NODE = shutil.which("node")
HAVE_MODEL = os.path.exists(os.path.join(ROOT, "runs", "modern_6L", "ckpt.pt")) and \
    os.path.exists(os.path.join(DOCS, "model", "meta.json"))

TEXTS = [
    "Once upon a time, there was a little girl named Lily.",
    "She said, \"Let's go!\" and they'd run. It's 3:45pm, 12345 apples...",
    "  spaces   and\ttabs\nnew lines\r\n\n  end ",
    "Unicode: naïve café, 東京, emoji 🙂👍🏽, Ünïcödé",
    "CAPS I'M YOU'LL WE'VE THEY'RE",
    "a<|endoftext|>b",
    "",
]
PROMPTS = ["Once upon a time", "Lily wanted to", "The little dog was very"]


@unittest.skipUnless(NODE and HAVE_MODEL, "needs Node.js and the trained model + docs/model export")
class WebParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from generate import load
        from llm.tokenizer import BPETokenizer

        cls.torch = torch
        cls.tok = BPETokenizer.load(os.path.join(ROOT, "data", "tokenizer.json"))
        cls.model, _ = load("modern_6L", "cpu")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"texts": TEXTS, "prompts": PROMPTS}, f)
        try:
            res = subprocess.run([NODE, os.path.join(HERE, "web_parity.mjs"), DOCS, f.name],
                                 capture_output=True, check=True, timeout=300)
        finally:
            os.unlink(f.name)
        cls.js = json.loads(res.stdout.decode("utf-8"))

    def test_export_matches_checkpoint(self):
        from export_web import tensor_order
        meta = json.load(open(os.path.join(DOCS, "model", "meta.json"), encoding="utf-8"))
        data = b"".join(t.detach().float().numpy().astype("<f2").tobytes() for _, t in tensor_order(self.model))
        self.assertEqual(hashlib.sha256(data).hexdigest(), meta["sha256"], "docs/model is stale: run export_web.py")

    def test_tokenizer_matches(self):
        for text, ids, decoded in zip(TEXTS, self.js["tokens"], self.js["decoded"]):
            self.assertEqual(ids, self.tok.encode(text), text)
            self.assertEqual(decoded, text)

    def test_logits_match_pytorch(self):
        torch = self.torch
        m = self.model
        backup = {k: v.clone() for k, v in m.state_dict().items()}
        try:
            with torch.no_grad():
                for p in m.parameters():
                    p.copy_(p.half().float())               # the browser's float16 weights
                for prompt, js in zip(PROMPTS, self.js["logits"]):
                    ids = torch.tensor([self.tok.encode(prompt)])
                    logits, _ = m(ids)
                    ref = logits[0, -1]
                    diff = (ref - torch.tensor(js)).abs().max().item()
                    self.assertLess(diff, 2e-3, f"{prompt!r}: max logit difference {diff}")
                    self.assertEqual(int(ref.argmax()), max(range(len(js)), key=js.__getitem__))
        finally:
            m.load_state_dict(backup)

    def test_float16_keeps_predictions(self):
        torch = self.torch
        with torch.no_grad():
            for prompt, js in zip(PROMPTS, self.js["logits"]):
                logits, _ = self.model(torch.tensor([self.tok.encode(prompt)]))
                full = set(logits[0, -1].topk(5).indices.tolist())
                half = set(sorted(range(len(js)), key=js.__getitem__, reverse=True)[:5])
                self.assertGreaterEqual(len(full & half), 4, prompt)


if __name__ == "__main__":
    unittest.main()
