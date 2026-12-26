"""個体の共通の口と、入れてある個体の一覧。

個体は、フォルダ1つ:
  manifest.json   {"name": 名前, "class": "モジュール:クラス", "persona": 話し方の指示 (省略可)}
  params.npz      数値 (クラスが使う場合)
  memory.json     出来事の記録 (話すと増える)
  *.py            その個体だけのプログラム (manifest の class がこのフォルダの中のモジュールを指す場合)

アプリは Individual の口だけを使う。中身が規則でも、学習したネットワークでも、別のLLMでも、同じに扱える。
個体のフォルダにあるプログラムは、このPCの上でそのまま実行される。信頼できる個体だけを入れること。
"""
from __future__ import annotations

import abc
import datetime as dt
import importlib
import json
import os
import sys
from pathlib import Path


def install_dir():
    return Path(os.environ.get("KOHAKU_INDIVIDUALS", Path(__file__).parent.parent / "individuals"))


class Individual(abc.ABC):
    """1つの個体。brain は言葉を作る部分 (llm.LLM のように、呼べば文やJSONを返すもの) で、個体の外から渡す。"""

    def __init__(self, path: Path, manifest: dict, brain):
        self.path, self.manifest, self.brain, self.name = Path(path), manifest, brain, manifest["name"]

    @abc.abstractmethod
    def respond(self, text: str, now: dt.datetime | None = None) -> dict:
        """発言を受け取り、返事を作り、経験として記録する。少なくとも {"id", "reply"} を持つ記録を返す"""

    @abc.abstractmethod
    def memories(self) -> list[dict]:
        """覚えていることの一覧。各 {"id", "t", "user", "note"}"""

    @abc.abstractmethod
    def fix(self, i: int, text: str) -> bool:
        """記憶の解釈を訂正する"""

    @abc.abstractmethod
    def forget(self, i: int) -> bool:
        """記憶を消す"""

    def state(self) -> dict:
        """今の内部状態を、人が読める形で返す (個体の作りによって中身は違う)"""
        return {}

    def save(self):
        """経験を保存する"""


def installed():
    """入れてある個体 → {名前: manifest}"""
    d = install_dir(); out = {}
    for m in sorted(d.glob("*/manifest.json")) if d.exists() else []:
        out[m.parent.name] = json.loads(m.read_text("utf-8"))
    return out


def load(name, brain) -> Individual:
    path = install_dir() / name
    if not (path / "manifest.json").exists(): raise FileNotFoundError(f"個体「{name}」が見つかりません。入っている個体: {', '.join(installed()) or 'なし'}")
    manifest = json.loads((path / "manifest.json").read_text("utf-8")); mod, _, cls = manifest["class"].partition(":")
    if (path / (mod.split(".")[0] + ".py")).exists() and str(path) not in sys.path: sys.path.insert(0, str(path))     # その個体だけのプログラム
    c = getattr(importlib.import_module(mod), cls)
    if not (isinstance(c, type) and issubclass(c, Individual)): raise TypeError(f"{manifest['class']} は Individual を継いでいません")
    return c(path, manifest, brain)
