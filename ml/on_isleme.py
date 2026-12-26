"""Ham olaylardan (events) deneme tablosu ve oyuncu tablosu üretir.

Kullanım:
    python ml/on_isleme.py data/events_rows.csv
    python ml/on_isleme.py data/events_rows.csv --haric <player_id>,<player_id>

Çıktılar (data/ içine):
    attempts.csv  her deneme bir satır: öznitelikler + quit + completion_time
    players.csv   her oyuncu bir satır: kümeleme için oyuncu düzeyi öznitelikler

Fonksiyonlar Nur'un Pipeline'ından da çağrılabilir:
    from on_isleme import olaylari_oku, deneme_tablosu, oyuncu_tablosu
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent.parent
LEVELS_JS = KOK / "game" / "js" / "levels.js"
BITIS = {"death": "death", "level_complete": "complete"}


def bolum_genislikleri(yol=LEVELS_JS):
    """levels.js içindeki bölüm genişlikleri: {1: 2600, 2: 3000, ...}"""
    metin = Path(yol).read_text(encoding="utf-8")
    genislikler = [int(w) for w in re.findall(r"name:\s*'[^']*',\s*width:\s*(\d+)", metin)]
    return {i + 1: w for i, w in enumerate(genislikler)}


def olaylari_oku(yol, surum="tur1", haric=()):
    """CSV'yi okur, çift kayıtları atar, yalnızca istenen turu bırakır, sıralar."""
    e = pd.read_csv(yol)
    once = len(e)
    e = e.drop_duplicates("event_id")
    if len(e) < once:
        print(f"  {once - len(e)} çift kayıt atıldı")
    if surum:
        e = e[e["game_version"] == surum]
    if haric:
        e = e[~e["player_id"].isin(haric)]
    # Aynı milisaniyedeki olaylar için mantıklı sıra (ör. level_complete -> game_complete).
    sira = {"level_start": 0, "jump": 1, "powerup": 1, "death": 2, "level_complete": 2, "game_complete": 3}
    e = e.assign(_sira=e["event"].map(sira))
    return e.sort_values(["player_id", "timestamp", "_sira"]).drop(columns="_sira").reset_index(drop=True)


def deneme_tablosu(e):
    """Her attempt_id için bir satır.

    Öznitelikler yalnızca o denemenin sonuna kadarki bilgiyi kullanır (veri sızıntısı yok).
    quit: oturumun son *biten* denemesi ve o oturumda oyun bitmemiş -> 1, aksi halde 0.
    """
    g = e.groupby("attempt_id")
    d = pd.DataFrame({
        "player_id": g["player_id"].first(),
        "session_id": g["session_id"].first(),
        "level": g["level"].first(),
        "difficulty": g["difficulty"].first(),
        "experience": g["experience"].first(),
        "device": g["device"].first(),
        "ab_group": g["ab_group"].first(),
        "start_ts": g["timestamp"].min(),
        "jumps": g["event"].apply(lambda s: (s == "jump").sum()),
        "powerups": g["event"].apply(lambda s: (s == "powerup").sum()),
        "mean_reaction_ms": g["reaction_ms"].mean(),  # yakında engel yoksa boş -> imputer
        "has_start": g["event"].apply(lambda s: (s == "level_start").any()),
    })

    bitis = e[e["event"].isin(BITIS)].groupby("attempt_id").agg(end_ts=("timestamp", "first"), outcome=("event", "first"))
    d = d.join(bitis)
    d["outcome"] = d["outcome"].map(BITIS).fillna("yarim")  # yarım: oyuncu deneme sürerken ayrıldı
    d["end_ts"] = d["end_ts"].fillna(g["timestamp"].max())
    d["death_x"] = e[e["event"] == "death"].groupby("attempt_id")["x"].first()
    d["duration_s"] = (d["end_ts"] - d["start_ts"]) / 1000
    d["jumps_per_s"] = d["jumps"] / d["duration_s"].where(d["duration_s"] > 0)

    oyun_biten = set(e.loc[e["event"] == "game_complete", "session_id"])
    d["session_completed_game"] = d["session_id"].isin(oyun_biten)

    d = d.reset_index().sort_values(["player_id", "start_ts"]).reset_index(drop=True)
    d["died"] = (d["outcome"] == "death").astype(int)
    d["completed"] = (d["outcome"] == "complete").astype(int)

    # Modelde kullanılacak satırlar: başlangıcı kayıtlı ve bitmiş denemeler.
    # Yarım denemeler çıkarılır: oyundaki model kararı deneme bitince ("Yandın!" / "Bölüm tamam!") verir,
    # ayrıca "ölmedi ve bitirmedi" bilgisi etiketi doğrudan ele verirdi.
    d["model_row"] = d["has_start"] & (d["outcome"] != "yarim")

    # ---- "O ana kadarki" öznitelikler (yalnızca model satırları üzerinden, oyuncu bazında) ----
    m = d[d["model_row"]].copy()
    p = m.groupby("player_id")
    m["attempt_no"] = p.cumcount() + 1                                     # oyuncunun kaçıncı denemesi
    m["attempt_in_level"] = m.groupby(["player_id", "level"]).cumcount() + 1  # o bölümde kaçıncı deneme
    m["deaths_in_level_so_far"] = m.groupby(["player_id", "level"])["died"].cumsum()
    m["deaths_so_far"] = p["died"].cumsum()
    m["levels_completed_so_far"] = p["completed"].cumsum()
    m["play_time_so_far_s"] = p["duration_s"].cumsum()
    m["prev_outcome"] = p["outcome"].shift(1).fillna("yok")
    # Üst üste ölüm sayısı (bu deneme dahil); bir başarı seriyi sıfırlar.
    seri = (m["died"] == 0).groupby(m["player_id"]).cumsum()
    m["consecutive_deaths"] = m.groupby([m["player_id"], seri])["died"].cumsum()

    # ---- Etiketler ----
    son_biten = m.groupby("session_id")["start_ts"].transform("max") == m["start_ts"]
    m["quit"] = (son_biten & ~m["session_completed_game"]).astype(int)
    m["completion_time"] = m["duration_s"].where(m["outcome"] == "complete")

    d = d.join(m.drop(columns=d.columns.intersection(m.columns)))
    sutunlar = ["attempt_id", "player_id", "session_id", "model_row", "outcome", "quit", "completion_time",
                "level", "attempt_no", "attempt_in_level", "duration_s", "died", "jumps", "jumps_per_s",
                "powerups", "mean_reaction_ms", "prev_outcome", "consecutive_deaths", "deaths_in_level_so_far",
                "deaths_so_far", "levels_completed_so_far", "play_time_so_far_s", "experience", "device",
                "difficulty", "ab_group", "death_x", "session_completed_game", "start_ts", "end_ts"]
    return d[sutunlar]


def oyuncu_tablosu(d, genislik=None):
    """Kümeleme için oyuncu başına özet (tüm turun verisi; denetimsiz olduğu için sızıntı sorunu yok)."""
    genislik = genislik or bolum_genislikleri()
    m = d[d["model_row"]].copy()
    m["speed_px_s"] = m["level"].map(genislik) / m["completion_time"]
    p = m.groupby("player_id")
    o = pd.DataFrame({
        "sessions": p["session_id"].nunique(),
        "attempts": p.size(),
        "deaths": p["died"].sum(),
        "death_rate": p["died"].mean(),
        "levels_completed": p["died"].size() - p["died"].sum(),
        "max_level": p["level"].max(),
        "mean_attempts_per_level": p.apply(lambda x: x.groupby("level").size().mean(), include_groups=False),
        "mean_completion_s": p["completion_time"].mean(),
        "mean_speed_px_s": p["speed_px_s"].mean(),
        "mean_reaction_ms": p["mean_reaction_ms"].mean(),
        "jumps_per_s": p["jumps"].sum() / p["duration_s"].sum(),
        "total_play_s": p["duration_s"].sum(),
        "quit_sessions": p["quit"].sum(),
        "experience": p["experience"].first(),
        "device": p["device"].first(),
    })
    o["finished_game"] = p["session_completed_game"].any().astype(int)
    return o.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", help="Supabase'den indirilen olay CSV'si")
    ap.add_argument("--surum", default="tur1", help="game_version filtresi (varsayılan: tur1)")
    ap.add_argument("--haric", default="", help="Ek olarak çıkarılacak player_id'ler, virgülle")
    ap.add_argument("--haric-dosya", default=str(KOK / "data" / "haric_oyuncular.txt"),
                    help="Her satırda bir player_id olan dosya (varsayılan: data/haric_oyuncular.txt)")
    ap.add_argument("--cikti", default=str(KOK / "data"), help="Çıktı klasörü")
    a = ap.parse_args()

    haric = [x.strip() for x in a.haric.split(",") if x.strip()]
    dosya = Path(a.haric_dosya)
    if dosya.exists():
        haric += [s.strip() for s in dosya.read_text(encoding="utf-8").splitlines()
                  if s.strip() and not s.strip().startswith("#")]
    tum = pd.read_csv(a.events, usecols=["player_id"])["player_id"]
    cikan = sorted(set(haric) & set(tum))
    if cikan:
        print(f"  Hariç tutulan oyuncu: {len(cikan)} ({(tum.isin(cikan)).sum()} olay)")
    e = olaylari_oku(a.events, a.surum, haric)
    d = deneme_tablosu(e)
    o = oyuncu_tablosu(d)

    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    d.to_csv(cikti / "attempts.csv", index=False)
    o.to_csv(cikti / "players.csv", index=False)

    m = d[d["model_row"]]
    print(f"Olay: {len(e)} | Oyuncu: {e['player_id'].nunique()} | Deneme: {len(d)} (modelde {len(m)})")
    print(f"quit=1: {int(m['quit'].sum())} / {len(m)}  ({m['quit'].mean():.1%})")
    print(f"completion_time dolu: {m['completion_time'].notna().sum()} | mean_reaction_ms boş: {m['mean_reaction_ms'].isna().sum()}")
    print(f"Yazıldı: {cikti / 'attempts.csv'}, {cikti / 'players.csv'}")


if __name__ == "__main__":
    main()
