"""Handlers de respuesta por intencion. Cada funcion devuelve un str."""

from __future__ import annotations

import sqlite3
from typing import Optional

from .entities import ExtractedEntities
from .games import resolve_game
from .intents import detect_period_output_mode
from .semantic import SemanticIndex


def answer_player_stat(conn: sqlite3.Connection, question: str, entities: ExtractedEntities) -> str:
    metric = entities.metric
    if not metric:
        return "No he detectado qu\u00e9 estad\u00edstica quieres consultar."

    metric_col, metric_label = metric
    matched_players = entities.players
    if not matched_players:
        return "No he podido identificar al jugador en la pregunta."

    player = matched_players[0]
    matchup_info = entities.matchup_info
    date_str = entities.date_str

    params: list = [player.athlete_id]
    query = "SELECT * FROM player_boxscores WHERE athlete_id = ?"

    if matchup_info and len(matchup_info.teams) == 1:
        query += " AND (team_display_name = ? OR opponent_team_name = ?)"
        params.extend([matchup_info.teams[0], matchup_info.teams[0]])
    elif matchup_info and len(matchup_info.teams) >= 2:
        query += " AND (team_display_name IN (?, ?) AND opponent_team_name IN (?, ?))"
        params.extend([
            matchup_info.teams[0], matchup_info.teams[1],
            matchup_info.teams[0], matchup_info.teams[1],
        ])

    if date_str:
        query += " AND substr(game_date_time,1,10) = ?"
        params.append(date_str)

    query += " ORDER BY game_date_time DESC LIMIT 1"
    row = conn.execute(query, params).fetchone()

    if not row:
        return f"No he encontrado estad\u00edsticas para {player.athlete_display_name}."

    if metric_col == "fg_pct":
        attempted = row["fg_attempted"]
        made = row["fg_made"]
        value = round(100 * made / attempted, 2) if attempted else 0.0
        detail = f" ({made}/{attempted} en tiros de campo)"
    elif metric_col == "three_pt_pct":
        attempted = row["three_pt_attempted"]
        made = row["three_pt_made"]
        value = round(100 * made / attempted, 2) if attempted else 0.0
        detail = f" ({made}/{attempted} en triples)"
    elif metric_col == "ft_pct":
        attempted = row["ft_attempted"]
        made = row["ft_made"]
        value = round(100 * made / attempted, 2) if attempted else 0.0
        detail = f" ({made}/{attempted} en tiros libres)"
    else:
        value = row[metric_col]
        detail = ""

    return (
        f"{player.athlete_display_name} hizo {value} {metric_label}{detail} "
        f"con {row['team_display_name']} contra {row['opponent_team_name']} "
        f"(game_id={row['game_id']}, fecha={str(row['game_date_time'])[:10]})."
    )


def answer_game_winner(conn: sqlite3.Connection, entities: ExtractedEntities) -> str:
    game, ambiguity_msg = resolve_game(
        conn,
        matchup_info=entities.matchup_info,
        date_str=entities.date_str,
    )

    if ambiguity_msg:
        return ambiguity_msg
    if not game:
        return "No he encontrado ning\u00fan partido que coincida con esa consulta."

    winner = game["home_team"] if game["home_winner"] else game["away_team"]
    loser = game["away_team"] if game["home_winner"] else game["home_team"]
    winner_score = game["home_score"] if game["home_winner"] else game["away_score"]
    loser_score = game["away_score"] if game["home_winner"] else game["home_score"]

    return (
        f"Gan\u00f3 {winner} contra {loser} por {winner_score}-{loser_score} "
        f"(game_id={game['game_id']}, fecha={game['game_date']})."
    )


def answer_period_events(conn: sqlite3.Connection, question: str, entities: ExtractedEntities) -> str:
    period = entities.period
    if period is None:
        return "No he podido identificar el periodo del partido."

    output_mode = detect_period_output_mode(question)
    player = entities.players[0] if entities.players else None

    game, ambiguity_msg = resolve_game(
        conn,
        matchup_info=entities.matchup_info,
        date_str=entities.date_str,
        player=player,
    )

    if ambiguity_msg:
        return ambiguity_msg
    if not game:
        return "No he podido identificar qu\u00e9 partido consultar para ese periodo."

    plays = conn.execute(
        """
        SELECT clock_display_value, team_name, text
        FROM play_by_play
        WHERE game_id = ? AND period_number = ?
        ORDER BY sequence_number ASC
        """,
        (game["game_id"], period),
    ).fetchall()

    if not plays:
        return "No he encontrado jugadas para ese periodo en el partido seleccionado."

    if output_mode == "summary":
        selected_plays = plays[:20]
        header = (
            f"Resumen del periodo {period} para {game['away_team']} @ "
            f"{game['home_team']} (game_id={game['game_id']}):"
        )
    else:
        selected_plays = plays
        header = (
            f"Play-by-play completo del periodo {period} para "
            f"{game['away_team']} @ {game['home_team']} "
            f"(game_id={game['game_id']}):"
        )

    lines = [header]
    for clk, team_name, text in selected_plays:
        lines.append(f"- {clk} | {team_name}: {text}")

    if output_mode == "summary" and len(plays) > len(selected_plays):
        lines.append(
            f"\nSe muestran {len(selected_plays)} jugadas de un total de "
            f"{len(plays)}. Si quieres todas, pide 'todas las jugadas del periodo'."
        )

    return "\n".join(lines)


def answer_recap_structured(conn: sqlite3.Connection, entities: ExtractedEntities) -> Optional[str]:
    player = entities.players[0] if entities.players else None

    game, ambiguity_msg = resolve_game(
        conn,
        matchup_info=entities.matchup_info,
        date_str=entities.date_str,
        player=player,
    )

    if ambiguity_msg:
        return ambiguity_msg
    if not game:
        return None

    row = conn.execute(
        "SELECT title, updated_at, body FROM recaps WHERE game_id = ? LIMIT 1",
        (game["game_id"],),
    ).fetchone()

    if not row:
        return "No he encontrado cr\u00f3nica para ese partido."

    title, updated_at, body = row
    body = body or ""
    short_body = body[:1200] + ("..." if len(body) > 1200 else "")

    return (
        f"Cr\u00f3nica: {title}\n"
        f"Fecha: {updated_at}\n"
        f"Partido: {game['away_team']} @ {game['home_team']} "
        f"(game_id={game['game_id']})\n\n"
        f"{short_body}"
    )


def answer_semantic_recap(
    question: str,
    entities: ExtractedEntities,
    semantic_index: Optional[SemanticIndex],
) -> str:
    if semantic_index is None:
        return (
            "No tengo el \u00edndice sem\u00e1ntico cargado, no puedo responder a "
            "preguntas narrativas en este momento."
        )

    results = semantic_index.search(
        question,
        top_k=4,
        filters={
            "teams": entities.teams,
            "date_str": entities.date_str,
        },
    )

    if not results:
        return "No he encontrado pasajes narrativos relevantes para esa consulta."

    lines = ["He encontrado estos fragmentos relevantes:"]
    for r in results:
        paragraph_col = (
            "paragraph_text" if "paragraph_text" in r else (
                "paragraph" if "paragraph" in r else (
                    "text" if "text" in r else (
                        "content" if "content" in r else (
                            "body" if "body" in r else None
                        )
                    )
                )
            )
        )
        paragraph_value = r.get(paragraph_col, "") if paragraph_col else ""

        lines.append(
            f"- [{r.get('game_date')}] {r.get('away_team')} @ {r.get('home_team')} | "
            f"p\u00e1rrafo {r.get('paragraph_order')} | score={round(r['score'], 4)}"
        )
        lines.append(f"  {str(paragraph_value)[:500]}")
    return "\n".join(lines)


def answer_compare_players(conn: sqlite3.Connection, question: str, entities: ExtractedEntities) -> str:
    metric = entities.metric
    matched_players = entities.players

    if len(matched_players) < 2:
        return "No he podido identificar claramente a los dos jugadores que quieres comparar."

    p1, p2 = matched_players[:2]
    date_str = entities.date_str
    results: list[dict] = []

    for p in [p1, p2]:
        params: list = [p.athlete_id]
        query = "SELECT * FROM player_boxscores WHERE athlete_id = ?"

        if date_str:
            query += " AND substr(game_date_time,1,10) = ?"
            params.append(date_str)

        query += " ORDER BY game_date_time DESC LIMIT 1"

        row = conn.execute(query, params).fetchone()
        if row:
            results.append({
                "player_name": p.athlete_display_name,
                "game_date": str(row["game_date_time"])[:10],
                "game_id": row["game_id"],
                "team_name": row["team_display_name"],
                "opponent_team_name": row["opponent_team_name"],
                "home_away": row["home_away"],
                "team_score": row["team_score"],
                "opponent_team_score": row["opponent_team_score"],
                "team_winner": row["team_winner"],
                "position": row["athlete_position_name"],
                "starter": row["starter"],
                "minutes_played": row["minutes_played"],
                "PTS": row["PTS"],
                "REB": row["REB"],
                "AST": row["AST"],
                "turnovers": row["turnovers"],
                "STL": row["STL"],
                "BLK": row["BLK"],
                "OREB": row["OREB"],
                "DREB": row["DREB"],
                "PF": row["PF"],
                "plus_minus": row["plus_minus"],
                "fg_made": row["fg_made"],
                "fg_attempted": row["fg_attempted"],
                "three_pt_made": row["three_pt_made"],
                "three_pt_attempted": row["three_pt_attempted"],
                "ft_made": row["ft_made"],
                "ft_attempted": row["ft_attempted"],
            })

    if len(results) < 2:
        if date_str:
            return "No he encontrado suficientes datos para comparar a esos dos jugadores en esa fecha."
        return "No he encontrado suficientes datos para comparar a esos dos jugadores."

    def compute_metric_value(r: dict, metric_col: str):
        if metric_col == "fg_pct":
            return round(100 * r["fg_made"] / r["fg_attempted"], 2) if r["fg_attempted"] else 0.0
        if metric_col == "three_pt_pct":
            return round(100 * r["three_pt_made"] / r["three_pt_attempted"], 2) if r["three_pt_attempted"] else 0.0
        if metric_col == "ft_pct":
            return round(100 * r["ft_made"] / r["ft_attempted"], 2) if r["ft_attempted"] else 0.0
        return r[metric_col]

    if metric is not None:
        metric_col, metric_label = metric

        for r in results:
            r["metric_value"] = compute_metric_value(r, metric_col)

        results_sorted = sorted(results, key=lambda x: x["metric_value"], reverse=True)
        a, b = results_sorted[0], results_sorted[1]

        same_date = a["game_date"] == b["game_date"]

        if date_str:
            context_msg = f"La comparaci\u00f3n se ha hecho usando el partido del {date_str}."
        else:
            if same_date:
                context_msg = (
                    f"La comparaci\u00f3n se ha hecho usando el \u00faltimo partido disponible "
                    f"de cada jugador, y ambos corresponden al mismo d\u00eda ({a['game_date']})."
                )
            else:
                context_msg = (
                    f"La comparaci\u00f3n se ha hecho usando el \u00faltimo partido disponible "
                    f"de cada jugador, pero corresponden a fechas distintas "
                    f"({a['game_date']} y {b['game_date']})."
                )

        if metric_col == "fg_pct":
            extra_a = f" ({a['fg_made']}/{a['fg_attempted']} en tiros de campo)"
            extra_b = f" ({b['fg_made']}/{b['fg_attempted']} en tiros de campo)"
        elif metric_col == "three_pt_pct":
            extra_a = f" ({a['three_pt_made']}/{a['three_pt_attempted']} en triples)"
            extra_b = f" ({b['three_pt_made']}/{b['three_pt_attempted']} en triples)"
        elif metric_col == "ft_pct":
            extra_a = f" ({a['ft_made']}/{a['ft_attempted']} en tiros libres)"
            extra_b = f" ({b['ft_made']}/{b['ft_attempted']} en tiros libres)"
        else:
            extra_a = ""
            extra_b = ""

        return (
            f"En la comparaci\u00f3n por {metric_label}, {a['player_name']} supera a "
            f"{b['player_name']}: {a['metric_value']}{extra_a} frente a "
            f"{b['metric_value']}{extra_b}. {context_msg} "
            f"\u00daltimo partido usado para {a['player_name']}: {a['team_name']} "
            f"vs {a['opponent_team_name']} (game_id={a['game_id']}, fecha={a['game_date']}). "
            f"\u00daltimo partido usado para {b['player_name']}: {b['team_name']} "
            f"vs {b['opponent_team_name']} (game_id={b['game_id']}, fecha={b['game_date']})."
        )

    r1, r2 = results[0], results[1]
    same_date = r1["game_date"] == r2["game_date"]

    if date_str:
        context_msg = f"La comparaci\u00f3n completa se ha hecho usando el partido del {date_str}."
    else:
        if same_date:
            context_msg = (
                f"La comparaci\u00f3n completa se ha hecho usando el \u00faltimo partido "
                f"disponible de cada jugador, y ambos corresponden al mismo d\u00eda "
                f"({r1['game_date']})."
            )
        else:
            context_msg = (
                f"La comparaci\u00f3n completa se ha hecho usando el \u00faltimo partido "
                f"disponible de cada jugador, pero corresponden a fechas distintas "
                f"({r1['game_date']} y {r2['game_date']})."
            )

    def yes_no(v):
        return "s\u00ed" if bool(v) else "no"

    def victory_defeat(v):
        return "victoria" if bool(v) else "derrota"

    def safe_pct(made, attempted):
        return round(100 * made / attempted, 2) if attempted else 0.0

    def format_player_block(r):
        return (
            f"{r['player_name']} ({r['position']}, titular: {yes_no(r['starter'])})\n"
            f"- Partido: {r['team_name']} vs {r['opponent_team_name']} "
            f"(game_id={r['game_id']}, fecha={r['game_date']}, {r['home_away']}, "
            f"resultado {r['team_score']}-{r['opponent_team_score']}, "
            f"{victory_defeat(r['team_winner'])})\n"
            f"- Minutos: {r['minutes_played']}\n"
            f"- Puntos: {r['PTS']}\n"
            f"- Rebotes: {r['REB']} (Ofensivos: {r['OREB']}, Defensivos: {r['DREB']})\n"
            f"- Asistencias: {r['AST']}\n"
            f"- Robos: {r['STL']}\n"
            f"- Tapones: {r['BLK']}\n"
            f"- P\u00e9rdidas: {r['turnovers']}\n"
            f"- Faltas personales: {r['PF']}\n"
            f"- Plus/Minus: {r['plus_minus']}\n"
            f"- Tiros de campo: {r['fg_made']}/{r['fg_attempted']} "
            f"({safe_pct(r['fg_made'], r['fg_attempted'])}%)\n"
            f"- Triples: {r['three_pt_made']}/{r['three_pt_attempted']} "
            f"({safe_pct(r['three_pt_made'], r['three_pt_attempted'])}%)\n"
            f"- Tiros libres: {r['ft_made']}/{r['ft_attempted']} "
            f"({safe_pct(r['ft_made'], r['ft_attempted'])}%)"
        )

    leaders = []
    stat_labels = {
        "PTS": "puntos",
        "REB": "rebotes",
        "AST": "asistencias",
        "STL": "robos",
        "BLK": "tapones",
        "OREB": "rebotes ofensivos",
        "DREB": "rebotes defensivos",
        "three_pt_made": "triples anotados",
        "minutes_played": "minutos jugados",
        "PF": "faltas personales",
        "ft_made": "tiros libres anotados",
        "ft_attempted": "tiros libres intentados",
    }

    for key, label in stat_labels.items():
        if r1[key] > r2[key]:
            leaders.append(f"{r1['player_name']} lidera en {label}")
        elif r2[key] > r1[key]:
            leaders.append(f"{r2['player_name']} lidera en {label}")

    response = (
        f"Comparaci\u00f3n completa entre {r1['player_name']} y {r2['player_name']}.\n"
        f"{context_msg}\n\n"
        f"{format_player_block(r1)}\n\n"
        f"{format_player_block(r2)}"
    )

    if leaders:
        response += "\n\nResumen comparativo:\n- " + "\n- ".join(leaders)

    return response


def answer_top_scorer_game(conn: sqlite3.Connection, entities: ExtractedEntities) -> str:
    game, ambiguity_msg = resolve_game(
        conn,
        matchup_info=entities.matchup_info,
        date_str=entities.date_str,
    )

    if ambiguity_msg:
        return ambiguity_msg
    if not game:
        return "No he podido identificar el partido del que quieres el m\u00e1ximo anotador."

    row = conn.execute(
        """
        SELECT athlete_display_name, team_display_name, PTS
        FROM player_boxscores
        WHERE game_id = ?
        ORDER BY PTS DESC, minutes_played DESC
        LIMIT 1
        """,
        (game["game_id"],),
    ).fetchone()

    if not row:
        return "No he encontrado estad\u00edsticas de anotaci\u00f3n para ese partido."

    return (
        f"El m\u00e1ximo anotador fue {row[0]} con {row[2]} puntos para {row[1]} "
        f"en el partido {game['away_team']} @ {game['home_team']} "
        f"(game_id={game['game_id']}, fecha={game['game_date']})."
    )
