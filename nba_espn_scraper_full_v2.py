import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
SUMMARY_URL = "https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
PLAYS_URL = "https://espndeportes.espn.com/basquetbol/nba/jugadas/_/juegoId/{game_id}"
BOX_URL = "https://espndeportes.espn.com/basquetbol/nba/ficha/_/juegoId/{game_id}"
RECAP_URL = "https://espndeportes.espn.com/basquetbol/nba/cronica/_/juegoId/{game_id}"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------
# Utilidades generales
# ---------------------------------------------------------
def create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "es-ES,es;q=0.9"})
    return session


def as_yyyymmdd(s: str) -> str:
    dt = datetime.strptime(s, "%Y%m%d")
    return dt.strftime("%Y%m%d")


def date_range(start_yyyymmdd: str, end_yyyymmdd: str) -> Iterable[pd.Timestamp]:
    start = pd.to_datetime(as_yyyymmdd(start_yyyymmdd), format="%Y%m%d")
    end = pd.to_datetime(as_yyyymmdd(end_yyyymmdd), format="%Y%m%d")
    if start > end:
        raise ValueError("La fecha de inicio no puede ser posterior a la fecha fin.")
    return pd.date_range(start, end, freq="D")


def safe_int(value: Any) -> Optional[int]:
    if value in (None, "", "null"):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value: Any) -> Optional[float]:
    if value in (None, "", "null"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def request_json(session: requests.Session, url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    resp = session.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def request_html(session: requests.Session, url: str) -> str:
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    return resp.text


# ---------------------------------------------------------
# 1) Scoreboard por rango de fechas
# ---------------------------------------------------------
def get_nba_scoreboard_day(session: requests.Session, date_yyyymmdd: str) -> pd.DataFrame:
    data = request_json(session, SCOREBOARD_URL, {"dates": date_yyyymmdd})

    rows: List[Dict[str, Any]] = []
    for event in data.get("events", []):
        competition = (event.get("competitions") or [{}])[0]
        competitors = competition.get("competitors") or []
        if len(competitors) != 2:
            continue

        a, b = competitors
        home, away = (a, b) if a.get("homeAway") == "home" else (b, a)
        venue = competition.get("venue") or {}
        status = (competition.get("status") or {}).get("type") or {}
        season = event.get("season") or {}

        rows.append(
            {
                "game_id": event.get("id"),
                "date_utc": event.get("date"),
                "season_year": season.get("year"),
                "season_type": season.get("type"),
                "status_name": status.get("name"),
                "status_description": status.get("description"),
                "completed": status.get("completed"),
                "neutral_site": competition.get("neutralSite"),
                "conference_competition": competition.get("conferenceCompetition"),
                "attendance": competition.get("attendance"),
                "venue": venue.get("fullName"),
                "city": (venue.get("address") or {}).get("city"),
                "state": (venue.get("address") or {}).get("state"),
                "home_team_id": (home.get("team") or {}).get("id"),
                "home_team": (home.get("team") or {}).get("displayName"),
                "home_abbr": (home.get("team") or {}).get("abbreviation"),
                "home_score": safe_int(home.get("score")),
                "home_winner": home.get("winner"),
                "away_team_id": (away.get("team") or {}).get("id"),
                "away_team": (away.get("team") or {}).get("displayName"),
                "away_abbr": (away.get("team") or {}).get("abbreviation"),
                "away_score": safe_int(away.get("score")),
                "away_winner": away.get("winner"),
                "plays_url": PLAYS_URL.format(game_id=event.get("id")),
                "boxscore_url": BOX_URL.format(game_id=event.get("id")),
                "recap_url": RECAP_URL.format(game_id=event.get("id")),
            }
        )

    return pd.DataFrame(rows)



def get_nba_scoreboard_range(session: requests.Session, start_yyyymmdd: str, end_yyyymmdd: str) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for d in date_range(start_yyyymmdd, end_yyyymmdd):
        dstr = d.strftime("%Y%m%d")
        try:
            day_df = get_nba_scoreboard_day(session, dstr)
            if not day_df.empty:
                frames.append(day_df)
                print(f"✓ {dstr}: {len(day_df)} partidos")
            else:
                print(f"- {dstr}: 0 partidos")
        except Exception as exc:
            print(f"✗ {dstr}: error al descargar scoreboard -> {exc}")
        time.sleep(0.2)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["game_id"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------
# 2) Summary JSON (boxscore + jugadas)
# ---------------------------------------------------------
def get_summary(session: requests.Session, game_id: str) -> Dict[str, Any]:
    return request_json(session, SUMMARY_URL, {"event": game_id})



def build_team_meta(summary: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    header = summary.get("header") or {}
    competitions = header.get("competitions") or []
    comp = competitions[0] if competitions else {}

    team_id_to_meta: Dict[str, Dict[str, Any]] = {}
    for t in comp.get("competitors") or []:
        team_obj = t.get("team") or {}
        tid = team_obj.get("id")
        logos = team_obj.get("logos") or []
        logo = team_obj.get("logo") or (logos[0].get("href") if logos else None)

        team_id_to_meta[str(tid)] = {
            "team_id": safe_int(tid),
            "team_uid": team_obj.get("uid"),
            "team_slug": team_obj.get("slug"),
            "team_location": team_obj.get("location"),
            "team_name": team_obj.get("name"),
            "team_display_name": team_obj.get("displayName"),
            "team_short_display_name": team_obj.get("shortDisplayName"),
            "team_abbreviation": team_obj.get("abbreviation"),
            "team_color": team_obj.get("color"),
            "team_alternate_color": team_obj.get("alternateColor"),
            "team_logo": logo,
            "home_away": t.get("homeAway"),
            "team_winner": t.get("winner"),
            "team_score": safe_int(t.get("score")),
            "records": json.dumps(t.get("records", []), ensure_ascii=False),
        }

    ids = list(team_id_to_meta.keys())
    if len(ids) == 2:
        a, b = ids
        team_id_to_meta[a]["opponent_team_id"] = team_id_to_meta[b].get("team_id")
        team_id_to_meta[a]["opponent_team_name"] = team_id_to_meta[b].get("team_display_name")
        team_id_to_meta[a]["opponent_team_abbreviation"] = team_id_to_meta[b].get("team_abbreviation")
        team_id_to_meta[a]["opponent_team_score"] = team_id_to_meta[b].get("team_score")

        team_id_to_meta[b]["opponent_team_id"] = team_id_to_meta[a].get("team_id")
        team_id_to_meta[b]["opponent_team_name"] = team_id_to_meta[a].get("team_display_name")
        team_id_to_meta[b]["opponent_team_abbreviation"] = team_id_to_meta[a].get("team_abbreviation")
        team_id_to_meta[b]["opponent_team_score"] = team_id_to_meta[a].get("team_score")

    return team_id_to_meta



def extract_game_meta(summary: Dict[str, Any], game_id: str) -> Dict[str, Any]:
    header = summary.get("header") or {}
    competitions = header.get("competitions") or []
    comp = competitions[0] if competitions else {}
    season_type = None
    if comp.get("seasonType"):
        season_type = comp["seasonType"].get("id") or comp["seasonType"].get("type")

    return {
        "game_id": safe_int(game_id),
        "game_uid": header.get("uid"),
        "game_date_time": comp.get("date"),
        "season": ((comp.get("season") or {}).get("year")),
        "season_type": season_type,
        "league": (((summary.get("leagues") or [{}])[0]).get("name")),
    }



def get_nba_player_boxscore(session: requests.Session, game_id: str) -> pd.DataFrame:
    summary = get_summary(session, game_id)
    boxscore = summary.get("boxscore")
    if not boxscore:
        return pd.DataFrame()

    game_meta = extract_game_meta(summary, game_id)
    team_meta = build_team_meta(summary)
    rows: List[Dict[str, Any]] = []

    for team_section in boxscore.get("players") or []:
        team = team_section.get("team") or {}
        team_id = str(team.get("id"))
        team_info = team_meta.get(team_id, {})
        home_away = team_section.get("homeAway") or team_info.get("home_away")

        for stat_group in team_section.get("statistics") or []:
            labels = stat_group.get("labels") or []
            names = stat_group.get("names") or []
            display_names = stat_group.get("displayNames") or []

            for athlete in stat_group.get("athletes") or []:
                ath_obj = athlete.get("athlete") or {}
                row = {
                    **game_meta,
                    **team_info,
                    "home_away": home_away,
                    "stats_group_name": stat_group.get("name"),
                    "athlete_id": safe_int(ath_obj.get("id")),
                    "athlete_uid": ath_obj.get("uid"),
                    "athlete_guid": ath_obj.get("guid"),
                    "athlete_display_name": ath_obj.get("displayName"),
                    "athlete_short_name": ath_obj.get("shortName"),
                    "athlete_jersey": ath_obj.get("jersey"),
                    "athlete_position_name": ((ath_obj.get("position") or {}).get("name")),
                    "athlete_position_abbreviation": ((ath_obj.get("position") or {}).get("abbreviation")),
                    "starter": athlete.get("starter"),
                    "ejected": athlete.get("ejected"),
                    "did_not_play": athlete.get("didNotPlay"),
                    "active": athlete.get("active"),
                    "reason": athlete.get("reason"),
                }

                for i, value in enumerate(athlete.get("stats") or []):
                    label = labels[i] if i < len(labels) else f"stat_{i}"
                    row[label] = value
                    if i < len(names):
                        row[f"stat_name_{i}"] = names[i]
                    if i < len(display_names):
                        row[f"stat_display_name_{i}"] = display_names[i]

                rows.append(row)

    return pd.DataFrame(rows)



def get_nba_play_by_play(session: requests.Session, game_id: str) -> pd.DataFrame:
    summary = get_summary(session, game_id)
    game_meta = extract_game_meta(summary, game_id)
    team_meta = build_team_meta(summary)
    rows: List[Dict[str, Any]] = []

    for play in summary.get("plays") or []:
        team = play.get("team") or {}
        team_id = str(team.get("id")) if team.get("id") is not None else None
        team_info = team_meta.get(team_id, {}) if team_id else {}
        clock = play.get("clock") or {}

        row = {
            **game_meta,
            "play_id": play.get("id"),
            "sequence_number": play.get("sequenceNumber"),
            "period_number": ((play.get("period") or {}).get("number")),
            "period_display_value": ((play.get("period") or {}).get("displayValue")),
            "clock_value": clock.get("value"),
            "clock_display_value": clock.get("displayValue"),
            "scoring_play": play.get("scoringPlay"),
            "score_value": play.get("scoreValue"),
            "team_id": team_info.get("team_id", safe_int(team.get("id"))),
            "team_name": team_info.get("team_display_name", team.get("displayName")),
            "team_abbreviation": team_info.get("team_abbreviation", team.get("abbreviation")),
            "home_away": team_info.get("home_away"),
            "text": play.get("text"),
            "away_score": safe_int(play.get("awayScore")),
            "home_score": safe_int(play.get("homeScore")),
            "wallclock": play.get("wallclock"),
            "shooting_play": play.get("shootingPlay"),
            "priority": play.get("priority"),
            "type_text": ((play.get("type") or {}).get("text")),
            "type_id": ((play.get("type") or {}).get("id")),
            "participants": json.dumps(play.get("participants", []), ensure_ascii=False),
            "links": json.dumps(play.get("links", []), ensure_ascii=False),
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 3) Crónicas desde HTML de ESPN Deportes
# ---------------------------------------------------------
CRONICA_SKIP_PREFIXES = (
    "facebook",
    "facebook messenger",
    "twitter",
    "email",
    "comparte",
)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text



def extract_recap_from_html(html: str, game_id: str) -> Dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    text_lines = [clean_text(line) for line in soup.get_text("\n").split("\n")]
    text_lines = [line for line in text_lines if line]

    title = None
    updated_at = None
    body_paragraphs: List[str] = []

    for idx, line in enumerate(text_lines):
        if line.startswith("Updated:"):
            updated_at = line.replace("Updated:", "").strip()
            continue

        # La crónica suele aparecer como segundo encabezado grande, en mayúsculas.
        if title is None and idx > 15 and len(line) > 8 and line == line.upper() and " " in line:
            title = line
            continue

        lower = line.lower()
        if lower.startswith(CRONICA_SKIP_PREFIXES):
            continue

        if updated_at and idx > 0:
            body_paragraphs.append(line)

    # Limpieza extra: quitamos ruido típico del layout.
    cleaned_body: List[str] = []
    for line in body_paragraphs:
        lower = line.lower()
        if line.startswith("#"):
            continue
        if line in {"Resumen", "Crónica", "Ficha", "Jugadas", "Estadísticas de Equipo", "Vídeos"}:
            continue
        if lower.startswith("salta al contenido principal"):
            continue
        if lower == "buscar":
            continue
        cleaned_body.append(line)

    # Nos quedamos con párrafos razonables.
    final_paragraphs = [p for p in cleaned_body if len(p) > 30]

    return {
        "game_id": safe_int(game_id),
        "title": title,
        "updated_at": updated_at,
        "paragraphs": final_paragraphs,
        "body": "\n\n".join(final_paragraphs),
    }



def get_nba_recap(session: requests.Session, game_id: str) -> Dict[str, Any]:
    html = request_html(session, RECAP_URL.format(game_id=game_id))
    recap = extract_recap_from_html(html, game_id)
    recap["url"] = RECAP_URL.format(game_id=game_id)
    return recap


# ---------------------------------------------------------
# 4) Scraper completo del rango
# ---------------------------------------------------------
def scrape_range(start_yyyymmdd: str, end_yyyymmdd: str, output_dir: Path, sleep_seconds: float = 0.35) -> None:
    session = create_session()
    ensure_dir(output_dir)

    games_df = get_nba_scoreboard_range(session, start_yyyymmdd, end_yyyymmdd)
    if games_df.empty:
        print("No se encontraron partidos en el rango indicado.")
        return

    games_df.to_csv(output_dir / "games.csv", index=False, encoding="utf-8")

    all_boxscores: List[pd.DataFrame] = []
    all_plays: List[pd.DataFrame] = []
    recaps_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for _, game in games_df.iterrows():
        game_id = str(game["game_id"])
        print(f"\nProcesando game_id={game_id} | {game['away_team']} @ {game['home_team']}")

        try:
            box_df = get_nba_player_boxscore(session, game_id)
            if not box_df.empty:
                all_boxscores.append(box_df)
                print(f"  - boxscore jugadores: {len(box_df)} filas")
            else:
                print("  - boxscore jugadores: vacío")
        except Exception as exc:
            errors.append({"game_id": game_id, "source": "boxscore", "error": str(exc)})
            print(f"  - ERROR boxscore: {exc}")

        try:
            plays_df = get_nba_play_by_play(session, game_id)
            if not plays_df.empty:
                all_plays.append(plays_df)
                print(f"  - jugadas: {len(plays_df)} filas")
            else:
                print("  - jugadas: vacío")
        except Exception as exc:
            errors.append({"game_id": game_id, "source": "plays", "error": str(exc)})
            print(f"  - ERROR jugadas: {exc}")

        try:
            recap = get_nba_recap(session, game_id)
            recaps_rows.append(recap)
            print(f"  - crónica: {len(recap.get('paragraphs', []))} párrafos")
        except Exception as exc:
            errors.append({"game_id": game_id, "source": "recap", "error": str(exc)})
            print(f"  - ERROR crónica: {exc}")

        time.sleep(sleep_seconds)

    if all_boxscores:
        pd.concat(all_boxscores, ignore_index=True).to_csv(output_dir / "player_boxscores.csv", index=False, encoding="utf-8")

    if all_plays:
        pd.concat(all_plays, ignore_index=True).to_csv(output_dir / "play_by_play.csv", index=False, encoding="utf-8")

    if recaps_rows:
        recaps_df = pd.DataFrame(recaps_rows)
        recaps_df.to_csv(output_dir / "recaps.csv", index=False, encoding="utf-8")
        with open(output_dir / "recaps.jsonl", "w", encoding="utf-8") as f:
            for row in recaps_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if errors:
        pd.DataFrame(errors).to_csv(output_dir / "errors.csv", index=False, encoding="utf-8")

    manifest_files = [
        "games.csv",
        "player_boxscores.csv",
        "play_by_play.csv",
        "recaps.csv",
        "recaps.jsonl",
    ]
    if errors:
        manifest_files.append("errors.csv")

    manifest = {
        "start": start_yyyymmdd,
        "end": end_yyyymmdd,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "files": manifest_files,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Datos guardados en: {output_dir.resolve()}")


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scraper NBA de ESPN Deportes: jugadas, boxscore de jugadores y crónicas por rango de fechas."
    )
    parser.add_argument("--start", required=True, help="Fecha inicio en formato YYYYMMDD")
    parser.add_argument("--end", required=True, help="Fecha fin en formato YYYYMMDD")
    parser.add_argument(
        "--output-dir",
        default="./nba_espn_output",
        help="Directorio de salida donde se guardarán los CSV/JSONL",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.35,
        help="Pausa entre peticiones por partido para no saturar el servidor",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    scrape_range(
        start_yyyymmdd=args.start,
        end_yyyymmdd=args.end,
        output_dir=Path(args.output_dir),
        sleep_seconds=args.sleep_seconds,
    )
