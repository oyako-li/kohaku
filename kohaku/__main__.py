"""個体を入れる・並べる・話す。
  python -m kohaku list
  python -m kohaku new 名前 [--like A|B|C] [--persona 話し方の指示] [--expressiveness 0〜1]      v0.2.1 の規則で動く個体を作る
  python -m kohaku talk 名前 [--llm ollama gemma4:12b]                   端末で話す (/state 内部状態  /memory 記憶  空行で終了)
"""
import argparse
import json
import sys

import llm as L

from . import Params, face, install_dir, installed, load


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list"); n = sub.add_parser("new"); n.add_argument("name"); n.add_argument("--like", default="C", choices="ABC"); n.add_argument("--persona"); n.add_argument("--expressiveness", type=float)
    t = sub.add_parser("talk"); t.add_argument("name"); t.add_argument("--llm", nargs=2, default=["ollama", "gemma4:12b"], metavar=("種類", "モデル"))
    a = p.parse_args()
    if a.cmd == "list":
        for name, m in installed().items(): print(f"{name}\t{m['class']}")
    elif a.cmd == "new":
        d = install_dir() / a.name
        if d.exists(): sys.exit(f"{a.name} は既にあります")
        d.mkdir(parents=True); Params.preset(a.like).save(d / "params.npz")
        (d / "manifest.json").write_text(json.dumps(dict(name=a.name, **{"class": "kohaku.rule:RuleIndividual"}, **(dict(persona=a.persona) if a.persona else {}), **(dict(expressiveness=a.expressiveness) if a.expressiveness is not None else {})), ensure_ascii=False, indent=1), "utf-8"); print(f"作りました: {d}")
    else:
        me = load(a.name, L.LLM(*a.llm)); print(f"{me.name} ({type(me).__name__})")
        while True:
            try: x = input("あなた: ").strip()
            except EOFError: break
            if not x: break
            if x == "/state": print(json.dumps(me.state(), ensure_ascii=False, indent=1))
            elif x == "/memory": [print(f"  {m['id']}: {m['note']}") for m in me.memories()]
            else:
                t = me.respond(x); print(f"{me.name}: {t['reply']}")
                if t.get("face"): print(f"  [表情] {face.summary(t['face'])}")


if __name__ == "__main__": main()
