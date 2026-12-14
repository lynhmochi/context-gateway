"""Private checks restored only in a fresh grading tree, run with Python -I -S -B."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))

from context_gateway.embeddings.base import l2_normalize, pack, unpack
from context_gateway.embeddings.hashing import HashingEmbedder
from context_gateway.util import split_identifier, words


def acronyms():
    assert split_identifier("getHTTPResponseCode42") == ["get", "http", "response", "code", "42"]
    assert words("XMLParser") == ["xmlparser", "xml", "parser"]
    assert HashingEmbedder().shares_features("http", "getHTTPStatus")


def unit_vectors():
    assert l2_normalize([-3, 4]) == [-0.6, 0.8]
    for kind in ("query", "document"):
        for vec in HashingEmbedder().embed(["red fox", "repeat repeat repeat"], kind=kind):
            assert math.isclose(math.hypot(*vec), 1.0)


def word_order():
    class Features(HashingEmbedder):
        def _add(self, vec, feature, weight):
            captured.append((feature, weight))

    captured = []
    Features().embed(["red and fox den"])
    assert captured == [("red", 1.0), ("fox", 1.0), ("den", 1.0), ("red fox", 0.5), ("fox den", 0.5)]
    left, right = HashingEmbedder().embed(["red fox", "fox red"])
    assert left != right


checks = {"acronyms": acronyms, "unit-vectors": unit_vectors, "word-order": word_order}
task, group = sys.argv[1:]
if group == "fail_to_pass":
    checks[task]()
else:
    assert group == "pass_to_pass"
    assert words("get_user_id") == ["get_user_id", "get", "user", "id"]
    assert l2_normalize([0, 0]) == [0, 0]
    assert list(unpack(pack([0.5, -1.0]))) == [0.5, -1.0]
    assert HashingEmbedder(32).embed(["the and"]) == [[0.0] * 32]
    for name, check in checks.items():
        if name != task:
            check()
print("passed")
