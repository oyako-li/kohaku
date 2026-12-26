"""コハク v0.3 の骨組み: 個体を、差し替えできる部品として扱う。

  Params      個体の数値 (配列)。ファイル1つに保存でき、個体ごとに違ってよい
  Dynamics    記録された出来事から、感情・価値観・記憶の強さ・注意を計算する (numpy)
  Memory      出来事の記録、想起、相手についての見立て、訂正・削除
  Individual  個体の共通の口。respond(発言) → 返事。個体の作り方が違っても、アプリからは同じに見える
  RuleIndividual  v0.2.1 と同じ規則で動く個体 (数値は Params から読む)
"""
from .core import EMO, FOCI, OBS, VALUES, Dynamics, Params
from .individual import Individual, install_dir, installed, load
from .memory import Memory

__all__ = ["EMO", "FOCI", "OBS", "VALUES", "Dynamics", "Params", "Memory", "Individual", "install_dir", "installed", "load"]
