import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, List, Tuple

import pandas as pd


STOP_RECAP_PATTERNS = [
    r"gestionar las preferencias de consentimiento",
    r"all rights reserved",
    r"© espn",
    r"consulta las proyecciones actualizadas",
    r"también te puede interesar",
    r"más de nba",
]

RELATED_NEWS_PATTERNS = [
    r"triple-doble",
    r"playoffs",
    r"ganaron cavaliers",
    r"victoria agónica",
    r"grizzlies dan por terminada",
    r"estiró su buen momento",
]

BAD_TEAM_PATTERNS = [r"\bworld\b", r"\bstars\b", r"\bstripes\b", r"\bteam stars\b", r"\bteam stripes\b"]
SPANISH_MONTHS = {
    "ene": 1, "enero": 1,
    "feb": 2, "febrero": 2,
    "mar": 3, "marzo": 3,
    "abr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "junio": 6,
    "jul": 7, "julio": 7,
    "ago": 8, "agosto": 8,
    "sep": 9, "sept": 9, "septiembre": 9,
    "oct": 10, "octubre": 10,
    "nov": 11, "noviembre": 11,
    "dic": 12, "diciembre": 12,
}

# ---------------------------------------------------------
# Utilidades
# ---------------------------------------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def safe_json_loads(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return None


def to_bool_series(series: pd.Series) -> pd.Series:
    mapping = {
        "true": True, "false": False, "1": True, "0": False,
        True: True, False: False,
    }
    return series.map(lambda x: mapping.get(str(x).strip().lower(), pd.NA) if pd.notna(x) else pd.NA).astype("boolean")


def parse_fraction(series: pd.Series, prefix: str) -> pd.DataFrame:
    extracted = series.astype("string").str.extract(r"(?P<made>\d+)-(?P<att>\d+)")
    out = pd.DataFrame(index=series.index)
    out[f"{prefix}_made"] = pd.to_numeric(extracted["made"], errors="coerce").astype("Int64")
    out[f"{prefix}_attempted"] = pd.to_numeric(extracted["att"], errors="coerce").astype("Int64")
    return out


def clean_text(text: Any) -> str:
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def has_bad_team(value: Any) -> bool:
    text = clean_text(value).lower()
    return any(re.search(p, text) for p in BAD_TEAM_PATTERNS)


def enforce_nullable_int(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def split_recap_paragraphs(value: Any) -> List[str]:
    if pd.isna(value):
        return []

    parsed = safe_json_loads(value)
    if isinstance(parsed, list):
        paragraphs = [clean_text(p) for p in parsed]
    else:
        paragraphs = [clean_text(p) for p in re.split(r"\n\n+", str(value))]

    paragraphs = [p for p in paragraphs if p]
    cleaned: List[str] = []
    for p in paragraphs:
        low = p.lower()
        if any(re.search(pattern, low) for pattern in STOP_RECAP_PATTERNS):
            break
        if p in {"Resumen", "Crónica", "Ficha", "Jugadas", "Vídeos"}:
            continue
        cleaned.append(p)

    final_paragraphs: List[str] = []
    for p in cleaned:
        low = p.lower()
        if any(re.search(pattern, low) for pattern in RELATED_NEWS_PATTERNS):
            break
        final_paragraphs.append(p)

    return [p for p in final_paragraphs if len(p) >= 25]


def infer_event_group(type_text: Any, text: Any) -> str:
    type_text = clean_text(type_text).lower()
    text = clean_text(text).lower()
    joined = f"{type_text} {text}"
    if any(x in joined for x in ["free throw", "jumper", "layup", "dunk", "shot", "triple", "three point"]):
        return "shot"
    if "rebound" in joined:
        return "rebound"
    if "foul" in joined:
        return "foul"
    if any(x in joined for x in ["turnover", "steal", "bad pass"]):
        return "turnover"
    if "timeout" in joined:
        return "timeout"
    if any(x in joined for x in ["substitution", "enters the game", "lineup"]):
        return "substitution"
    if any(x in joined for x in ["jumpball", "jump ball"]):
        return "jumpball"
    if any(x in joined for x in ["block", "blk"]):
        return "block"
    if any(x in joined for x in ["violation", "kicked ball"]):
        return "violation"
    if any(x in joined for x in ["end of", "start of"]):
        return "period_marker"
    return "other"


def normalize_updated_at(value: Any, fallback_game_date: Any) -> str:
    raw = clean_text(value)
    fallback = clean_text(fallback_game_date)
    if not raw:
        return fallback

    low = raw.lower().replace(".", "")
    m = re.search(r"(\d{1,2})\s+de\s+([a-záéíóú]+),?\s+(\d{4})", low)
    if not m:
        return raw

    day = int(m.group(1))
    month_text = m.group(2)
    year = int(m.group(3))
    month = SPANISH_MONTHS.get(month_text)
    if month is None:
        return raw

    normalized = f"{year:04d}-{month:02d}-{day:02d}"

    if fallback:
        try:
            game_year = int(str(fallback)[:4])
            # Si el año no coincide con el partido, usamos la fecha del partido como valor fiable.
            if year != game_year:
                return fallback
        except Exception:
            pass
    return normalized


# ---------------------------------------------------------
# Limpieza
# ---------------------------------------------------------
def clean_games(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates(subset=["game_id"]).reset_index(drop=True)

    int_cols = ["game_id", "season_year", "season_type", "attendance", "home_team_id", "home_score", "away_team_id", "away_score"]
    df = enforce_nullable_int(df, int_cols)

    bool_cols = ["completed", "neutral_site", "conference_competition", "home_winner", "away_winner"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = to_bool_series(df[col])

    df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce", utc=True)
    df["game_date"] = df["date_utc"].dt.strftime("%Y-%m-%d")
    df["game_year"] = df["date_utc"].dt.year.astype("Int64")
    df["game_month"] = df["date_utc"].dt.month.astype("Int64")

    for col in ["venue", "city", "state", "home_team", "away_team", "home_abbr", "away_abbr"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # Eliminar partidos con WORLD / STARS / STRIPES.
    bad_mask = df["home_team"].apply(has_bad_team) | df["away_team"].apply(has_bad_team) | df["home_abbr"].apply(has_bad_team) | df["away_abbr"].apply(has_bad_team)
    df = df.loc[~bad_mask].reset_index(drop=True)
    return df


def clean_player_boxscores(df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    game_lookup = games_df[["game_id", "season_year", "season_type", "date_utc"]].drop_duplicates()
    df = df.merge(game_lookup, on="game_id", how="inner", suffixes=("", "_games"))

    # Quitar cualquier fila ligada a equipos no deseados.
    bad_mask = (
        df.get("team_display_name", pd.Series("", index=df.index)).apply(has_bad_team)
        | df.get("team_name", pd.Series("", index=df.index)).apply(has_bad_team)
        | df.get("team_abbreviation", pd.Series("", index=df.index)).apply(has_bad_team)
        | df.get("opponent_team_name", pd.Series("", index=df.index)).apply(has_bad_team)
        | df.get("opponent_team_abbreviation", pd.Series("", index=df.index)).apply(has_bad_team)
    )
    df = df.loc[~bad_mask].reset_index(drop=True)

    df["season"] = pd.to_numeric(df.get("season"), errors="coerce").fillna(df["season_year"])
    df["season_type"] = pd.to_numeric(df.get("season_type"), errors="coerce").fillna(df["season_type_games"])
    df["league"] = df.get("league", pd.Series(index=df.index)).fillna("NBA")
    df["game_date_time"] = pd.to_datetime(df.get("game_date_time"), errors="coerce", utc=True)
    df["game_date_time"] = df["game_date_time"].fillna(df["date_utc"])

    numeric_cols = [
        "game_id", "season", "season_type", "team_id", "team_score", "opponent_team_id", "opponent_team_score",
        "athlete_id", "athlete_jersey", "PTS", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF", "+/-", "MIN"
    ]
    df = enforce_nullable_int(df, [])
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    bool_cols = ["team_winner", "starter", "ejected", "did_not_play", "active"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = to_bool_series(df[col])

    if "FG" in df.columns:
        df = pd.concat([df, parse_fraction(df["FG"], "fg")], axis=1)
    if "3PT" in df.columns:
        df = pd.concat([df, parse_fraction(df["3PT"], "three_pt")], axis=1)
    if "FT" in df.columns:
        df = pd.concat([df, parse_fraction(df["FT"], "ft")], axis=1)

    df["minutes_played"] = pd.to_numeric(df.get("MIN"), errors="coerce")
    df["played"] = (~df.get("did_not_play", pd.Series(False, index=df.index)).fillna(False)) & (df["minutes_played"].fillna(0) > 0)
    df["played"] = df["played"].astype("boolean")

    text_cols = [
        "team_display_name", "team_abbreviation", "home_away", "opponent_team_name",
        "opponent_team_abbreviation", "athlete_display_name", "athlete_short_name",
        "athlete_position_name", "athlete_position_abbreviation", "reason"
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # Quitar columnas redundantes / heredadas del scraping.
    drop_cols = [
        "game_uid", "team_uid", "records", "stats_group_name", "season_year", "season_type_games", "date_utc",
        "FG", "3PT", "FT", "MIN", "team_slug", "team_location", "team_name", "team_short_display_name",
        "team_color", "team_alternate_color", "team_logo", "athlete_uid", "athlete_guid"
    ]
    stat_name_cols = [c for c in df.columns if c.startswith("stat_name_") or c.startswith("stat_display_name_")]
    df = df.drop(columns=[c for c in drop_cols + stat_name_cols if c in df.columns], errors="ignore")

    # Enteros bonitos donde toca.
    int_like_cols = [
        "game_id", "season", "season_type", "team_id", "team_score", "opponent_team_id", "opponent_team_score",
        "athlete_id", "athlete_jersey", "PTS", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF", "+/-",
        "fg_made", "fg_attempted", "three_pt_made", "three_pt_attempted", "ft_made", "ft_attempted"
    ]
    df = enforce_nullable_int(df, [c for c in int_like_cols if c in df.columns])
    if "minutes_played" in df.columns:
        df["minutes_played"] = pd.to_numeric(df["minutes_played"], errors="coerce")

    preferred_cols = [
        "game_id", "game_date_time", "season", "season_type", "league",
        "team_id", "team_display_name", "team_abbreviation", "home_away", "team_score",
        "opponent_team_id", "opponent_team_name", "opponent_team_abbreviation", "opponent_team_score",
        "athlete_id", "athlete_display_name", "athlete_short_name", "athlete_jersey",
        "athlete_position_name", "athlete_position_abbreviation", "starter", "played", "did_not_play", "active", "reason",
        "minutes_played", "PTS", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF", "+/-",
        "fg_made", "fg_attempted", "three_pt_made", "three_pt_attempted", "ft_made", "ft_attempted", "team_winner"
    ]
    existing = [c for c in preferred_cols if c in df.columns]
    df = df[existing]
    return df


def clean_play_by_play(df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    game_lookup = games_df[["game_id", "season_year", "season_type", "date_utc"]].drop_duplicates()
    df = df.merge(game_lookup, on="game_id", how="inner", suffixes=("", "_games"))

    # Eliminar registros ligados a equipos no deseados.
    bad_mask = (
        df.get("team_name", pd.Series("", index=df.index)).apply(has_bad_team)
        | df.get("team_abbreviation", pd.Series("", index=df.index)).apply(has_bad_team)
    )
    df = df.loc[~bad_mask].reset_index(drop=True)

    df["season"] = pd.to_numeric(df.get("season"), errors="coerce").fillna(df["season_year"])
    df["season_type"] = pd.to_numeric(df.get("season_type"), errors="coerce").fillna(df["season_type_games"])
    df["league"] = df.get("league", pd.Series(index=df.index)).fillna("NBA")

    numeric_cols = ["game_id", "play_id", "sequence_number", "period_number", "score_value", "team_id", "away_score", "home_score", "type_id", "season", "season_type"]
    df = enforce_nullable_int(df, [c for c in numeric_cols if c in df.columns])

    for col in ["scoring_play", "shooting_play"]:
        if col in df.columns:
            df[col] = to_bool_series(df[col])

    for col in ["game_date_time", "wallclock"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    df["game_date_time"] = df["game_date_time"].fillna(df["date_utc"])

    if "clock_display_value" in df.columns:
        mmss = df["clock_display_value"].astype("string").str.extract(r"(?P<mm>\d{1,2}):(?P<ss>\d{2})")
        df["seconds_remaining_in_period"] = (
            pd.to_numeric(mmss["mm"], errors="coerce").fillna(0) * 60
            + pd.to_numeric(mmss["ss"], errors="coerce").fillna(0)
        ).astype("Int64")

    parsed = df["participants"].apply(safe_json_loads) if "participants" in df.columns else pd.Series([[]] * len(df))
    df["participant_ids"] = parsed.apply(
        lambda lst: [int(x.get("athlete", {}).get("id")) for x in lst if isinstance(x, dict) and x.get("athlete", {}).get("id")]
        if isinstance(lst, list) else []
    )
    df["n_participants"] = df["participant_ids"].apply(len).astype("Int64")
    df["participant_ids"] = df["participant_ids"].apply(lambda x: json.dumps(x, ensure_ascii=False))

    df["event_group"] = df.apply(lambda row: infer_event_group(row.get("type_text"), row.get("text")), axis=1)
    df["is_scoring_play"] = df.get("scoring_play", pd.Series(False, index=df.index)).fillna(False).astype("boolean")
    df["is_foul"] = df["event_group"].eq("foul").astype("boolean")
    df["is_rebound"] = df["event_group"].eq("rebound").astype("boolean")
    df["is_turnover"] = df["event_group"].eq("turnover").astype("boolean")

    for col in ["team_name", "team_abbreviation", "home_away", "text", "type_text", "period_display_value"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    # Compactar también esta tabla un poco.
    drop_cols = ["season_year", "season_type_games", "date_utc", "priority", "links"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    df = df.sort_values(["game_id", "sequence_number"], kind="stable").reset_index(drop=True)
    return df


def clean_recaps(df: pd.DataFrame, games_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    game_lookup = games_df[["game_id", "game_date", "home_team", "away_team", "home_abbr", "away_abbr"]].drop_duplicates()
    df = df.merge(game_lookup, on="game_id", how="inner")

    # Eliminar partidos ligados a equipos no deseados por seguridad.
    bad_mask = (
        df["home_team"].apply(has_bad_team) | df["away_team"].apply(has_bad_team)
        | df["home_abbr"].apply(has_bad_team) | df["away_abbr"].apply(has_bad_team)
    )
    df = df.loc[~bad_mask].reset_index(drop=True)

    source_col = "body" if "body" in df.columns else "paragraphs"
    df["clean_paragraphs"] = df[source_col].apply(split_recap_paragraphs)
    df["body"] = df["clean_paragraphs"].apply(lambda x: "\n\n".join(x))
    df["n_paragraphs"] = df["clean_paragraphs"].apply(len).astype("Int64")
    df["is_noisy_or_empty"] = (df["n_paragraphs"].fillna(0) == 0).astype("boolean")

    df["title"] = df.get("title", pd.Series(index=df.index)).astype("string")
    df["title"] = df["title"].fillna(df["away_team"] + " @ " + df["home_team"] + " - Recap")
    df["updated_at"] = df.apply(lambda row: normalize_updated_at(row.get("updated_at"), row.get("game_date")), axis=1)

    paragraph_rows = []
    for _, row in df.iterrows():
        for idx, paragraph in enumerate(row["clean_paragraphs"], start=1):
            paragraph_rows.append(
                {
                    "game_id": row["game_id"],
                    "paragraph_id": idx,
                    "title": row["title"],
                    "updated_at": row["updated_at"],
                    "away_team": row["away_team"],
                    "home_team": row["home_team"],
                    "text": paragraph,
                }
            )
    recap_paragraphs = pd.DataFrame(paragraph_rows)

    recap_clean = df[["game_id", "title", "updated_at", "away_team", "home_team", "n_paragraphs", "is_noisy_or_empty", "body", "url"]]
    return recap_clean, recap_paragraphs


def build_players_table(box_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["athlete_id", "athlete_display_name", "athlete_short_name", "athlete_jersey", "athlete_position_name", "athlete_position_abbreviation"] if c in box_df.columns]
    players = box_df[cols].dropna(subset=["athlete_id"]).drop_duplicates(subset=["athlete_id"]).copy()
    players = players.sort_values("athlete_display_name", kind="stable").reset_index(drop=True)
    return players


def build_teams_table(games_df: pd.DataFrame) -> pd.DataFrame:
    home = games_df[["home_team_id", "home_team", "home_abbr"]].rename(columns={"home_team_id": "team_id", "home_team": "team_name", "home_abbr": "team_abbreviation"})
    away = games_df[["away_team_id", "away_team", "away_abbr"]].rename(columns={"away_team_id": "team_id", "away_team": "team_name", "away_abbr": "team_abbreviation"})
    teams = pd.concat([home, away], ignore_index=True)
    teams = teams.dropna(subset=["team_id"]).drop_duplicates(subset=["team_id"]).sort_values("team_name", kind="stable").reset_index(drop=True)
    # Quitamos por seguridad equipos especiales.
    bad_mask = teams["team_name"].apply(has_bad_team) | teams["team_abbreviation"].apply(has_bad_team)
    teams = teams.loc[~bad_mask].reset_index(drop=True)
    return teams


def run_pipeline(input_dir: Path, output_dir: Path) -> None:
    ensure_dir(output_dir)

    games = read_csv(input_dir / "games.csv")
    pbp = read_csv(input_dir / "play_by_play.csv")
    box = read_csv(input_dir / "player_boxscores.csv")
    recaps = read_csv(input_dir / "recaps.csv")

    clean_games_df = clean_games(games)
    clean_box_df = clean_player_boxscores(box, clean_games_df)
    clean_pbp_df = clean_play_by_play(pbp, clean_games_df)
    clean_recaps_df, recap_paragraphs_df = clean_recaps(recaps, clean_games_df)
    players_df = build_players_table(clean_box_df)
    teams_df = build_teams_table(clean_games_df)

    clean_games_df.to_csv(output_dir / "clean_games.csv", index=False, encoding="utf-8")
    clean_box_df.to_csv(output_dir / "clean_player_boxscores.csv", index=False, encoding="utf-8")
    clean_pbp_df.to_csv(output_dir / "clean_play_by_play.csv", index=False, encoding="utf-8")
    clean_recaps_df.to_csv(output_dir / "clean_recaps.csv", index=False, encoding="utf-8")
    recap_paragraphs_df.to_csv(output_dir / "recap_paragraphs.csv", index=False, encoding="utf-8")
    players_df.to_csv(output_dir / "players.csv", index=False, encoding="utf-8")
    teams_df.to_csv(output_dir / "teams.csv", index=False, encoding="utf-8")

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "rows": {
            "clean_games": len(clean_games_df),
            "clean_player_boxscores": len(clean_box_df),
            "clean_play_by_play": len(clean_pbp_df),
            "clean_recaps": len(clean_recaps_df),
            "recap_paragraphs": len(recap_paragraphs_df),
            "players": len(players_df),
            "teams": len(teams_df),
        },
        "files": [
            "clean_games.csv", "clean_player_boxscores.csv", "clean_play_by_play.csv",
            "clean_recaps.csv", "recap_paragraphs.csv", "players.csv", "teams.csv"
        ],
    }
    with open(output_dir / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("✅ Limpieza v2 completada")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Limpieza del dataset NBA scrapeado desde ESPN (v2).")
    parser.add_argument("--input-dir", required=True, help="Carpeta con games.csv, play_by_play.csv, player_boxscores.csv y recaps.csv")
    parser.add_argument("--output-dir", required=True, help="Carpeta donde guardar el dataset limpio")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(Path(args.input_dir), Path(args.output_dir))
