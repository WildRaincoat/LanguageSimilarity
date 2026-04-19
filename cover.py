import pandas as pd
import re
from typdiv_sampling.evaluation import Evaluator

TARGET_LANGS = [
    "English","German","Danish","Swedish","Afrikaans",
    "French","Italian","Spanish","Portuguese","Romanian",
    "Russian","Ukrainian","Belarusian","Bulgarian","Polish",
    "Greek","Lithuanian","Latvian","Hindi","Marathi","Bengali", "Estonian",
    "Persian","Finnish","Turkish","Azerbaijani","Uzbek","Kazakh","Kyrgyz",
    "Arabic","Indonesian","Malay","Javanese","Malayalam","Vietnamese", "Hungarian",
    "Chinese","Burmese","Japanese","Korean","Thai","Mongolian","Swahili","Yoruba","Basque",
]

def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

# 1) 找到 grambank 的 languages.csv（prepare-data.sh 下载后的位置）
# 你需要把这个路径改成你本地真实位置（用 find/ls 搜一下）
LANG_CSV = "./typdiv-sampling/languages.csv"  # <- 改成你的真实路径

lang = pd.read_csv(LANG_CSV)

# 2) 建 Name -> Glottocode 索引
# Grambank languages.csv 通常有 Name / Glottocode / ID 等列
name2glotto = {norm(n): g for n, g in zip(lang["Name"].astype(str), lang["Glottocode"].astype(str))}

# 3) 自动匹配
missing = []
glottos = []
for t in TARGET_LANGS:
    k = norm(t)
    if k in name2glotto and name2glotto[k] != "nan":
        glottos.append(name2glotto[k])
    else:
        missing.append(t)

print("matched:", len(glottos))
print("missing:", missing)

# 4) 对 missing 的，手工补一个映射（你之前 MANUAL_MAP 的思路）
MANUAL = {
    # "German": "stan1295",
    # "Afrikaans": "afri1274",
    "Spanish": "stan1289",
    "Romanian": "arom1237",
    "Bulgarian": "mace1250",
    "Greek": "mode1248",
    "Bengali": "oriy1255",
    "Uzbek": "nort2690",
    # "Kazakh": "kaza1248",
    "Arabic": "gulf1241",
    "Mongolian": "halh1238",
    # "Yoruba": "yoru1245",

    # resolved ones
    "Persian": "west2369",        # Central Persian (Farsi)
    "Azerbaijani": "nort2697",    # North Azerbaijani
    # "Kyrgyz": "kirg1245",         # Kyrgyz
    "Malay": "stan1306",          # Standard Malay
    "Chinese": "mand1415",        # Mandarin / Common Chinese
}

for t in missing:
    if t in MANUAL:
        glottos.append(MANUAL[t])

# 5) 计算指标
evaluator = Evaluator()
res = evaluator.evaluate_sample(glottos)
print(res)
