# コハク v0.2

7日間、中身の違う3つの個体と、条件を伏せたまま話すアプリです。このPCの中だけで動きます。

## 始め方 (Mac)

```
cd kokoro2
python3 -m venv .venv && source .venv/bin/activate
pip install cryptography anthropic
python app.py check      # 接続試験。本物のLLMで3条件×2往復 (保存しません)
python app.py            # 起動。合言葉を決めると、ブラウザが開きます
```

- **Ollamaを使う場合**: Ollamaを起動しておけば、入っているモデルが選択肢に出ます。会話は外に出ません。`check ollama モデル名` で指定できます。
- **Claude APIを使う場合**: 起動前に `export ANTHROPIC_API_KEY=...`。会話の内容がAnthropicに送られ、料金がかかります。1発言につき通常3回呼び出します。
- 2回目からは `source .venv/bin/activate && python app.py`。

## 1日の流れ

3つの個体と順番に、それぞれ5回以上話し、8項目を評価します。順番は日ごとに変わります。7日目の後に割り当てを開示し、`python app.py cf` で「感情を抜いたら応答は変わるか」を確かめます。

## 知っておくこと

- **合言葉を忘れると、記録は復元できません。** 記録は `data/` に暗号化されます。Time Machineなどの控えには、消す前の暗号化ファイルが残ることがあります。
- 途中でLLMや `prereg.json` (判定基準) を変えないでください。変えると画面に警告が出ます。
- 個体に「感情はある？」と直接聞くと、答えから条件を推測できる場合があります。最後まで控えるのがおすすめです。
- やめたくなったら、いつでもやめて構いません。`python app.py reveal` で途中でも開示できます。
- つらい状況の発言には、役柄より安全を優先した返答に切り替わります。専門の支援の代わりにはなりません。

## ファイル

`mind.py` 状態の計算(LLM不使用) / `agent.py` 応答の流れ・訂正・削除・反実仮想 / `llm.py` 接続 / `app.py` 実験・暗号化・画面 / `prereg.json` 判定基準 / `test_v02.py` 自動テスト
