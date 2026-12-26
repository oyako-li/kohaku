"""セルの学習・評価に使う合成データを作る:  python experiments/cell/make_data.py [人数]
架空の話し相手が、AIに6日間にわたって話した発言の列。LLM (gemma4:12b) が作ったもので、本物の人の会話ではない。
同じ人の話題が日をまたいで進むように作らせる (予定 → 結果、悩み → 変化)。記憶や状態が次の発言の予測に役立つ余地を作るため。"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2]))
import llm as L

JOBS = ["看護師", "高校の数学教師", "ラーメン店の店主", "新人のプログラマー", "大学院生 (生物学)", "トラック運転手", "保育士", "市役所の職員", "フリーのイラストレーター", "農家", "美容師", "介護職員", "営業職", "書店員", "定年退職した元技術者", "専業主夫", "バンドのドラマー", "薬剤師", "建築士", "コールセンターの社員"]
HOBBIES = ["登山", "将棋", "家庭菜園", "釣り", "編み物", "ランニング", "古い映画", "パン作り", "天体観測", "ピアノ", "キャンプ", "読書会", "ボルダリング", "写真", "ゲーム実況を見ること", "陶芸", "サウナ", "鉄道旅行", "俳句", "猫の世話"]
WORRIES = ["親の介護が始まりそう", "転職するか迷っている", "子どもが学校に行きたがらない", "腰を痛めた", "同僚とうまくいっていない", "引っ越し先が決まらない", "資格試験が近い", "貯金が減ってきた", "友人と喧嘩した", "眠れない日が続いている", "店の売上が落ちている", "恋人と遠距離になった", "昇進を打診された", "ペットが病気", "大事な発表が近い", "禁煙を始めた"]
EVENTS = ["週末に旅行に行く", "来週に健康診断がある", "家族の誕生日がある", "趣味の大会に出る", "古い友人と再会する", "新しい道具を買った", "引っ越しの下見に行く", "面接を受ける", "家の修理を頼んだ", "地域の祭りを手伝う"]
TONES = ["淡々と短く話す", "よくしゃべり、話が脱線する", "丁寧で控えめ", "冗談が多い", "理屈っぽい", "感情をそのまま出す"]
S = dict(type="object", required=["utterances"], properties=dict(utterances=dict(type="array", minItems=24, maxItems=24, items=dict(type="object", required=["day", "text"], properties=dict(day=dict(type="integer", minimum=1, maximum=6), text=dict(type="string"))))))

def main(n):
    rnd = random.Random(0); llm = L.LLM("ollama", "gemma4:12b"); out = Path(__file__).parent / "data.jsonl"; done = sum(1 for _ in out.open()) if out.exists() else 0
    for i in range(n):
        p = dict(job=rnd.choice(JOBS), hobby=rnd.sample(HOBBIES, 2), worry=rnd.choice(WORRIES), event=rnd.choice(EVENTS), tone=rnd.choice(TONES), age=rnd.randrange(19, 75))
        if i < done: continue
        sysm = f"""ある人物が、話し相手のAIに6日間にわたって話しかけた発言を、時系列で24個作ってください。1日に4個ずつ。AIの返事は書かない。
人物: {p['age']}歳、{p['job']}。趣味は{p['hobby'][0]}と{p['hobby'][1]}。気がかり: {p['worry']}。近い予定: {p['event']}。話し方: {p['tone']}。
- 各発言は1〜2文の日本語。その人が実際に言いそうな、具体的な内容にする (固有の出来事、場所、物の名前を入れる)。
- 話題は日をまたいで進む: 予定は後の日に結果が出る。気がかりは少しずつ変わる。前に話したことに後の日で触れる。
- 毎日、新しい小さな出来事も1つは入れる。
JSONで返す: {{"utterances":[{{"day":1,"text":"…"}}, …]}}"""
        d = llm.json(sysm, [dict(role="user", content="作ってください。")], S, lambda d: len(d.get("utterances", [])) == 24 and all(L.japanese(u["text"]) for u in d["utterances"]), 3000, .9)
        if not d: print(f"{i}: 作れず", flush=True); continue
        u = sorted(d["utterances"], key=lambda x: x["day"])                      # 並べ替えは安定。日の中の順はそのまま
        with out.open("a") as f: f.write(json.dumps(dict(id=i, persona=p, utterances=u), ensure_ascii=False) + "\n")
        print(f"{i}: {u[0]['text'][:40]} … {u[-1]['text'][:40]}", flush=True)

if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
