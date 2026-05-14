# EDA del dataset NBA limpio

## Resumen general

- n_games: **915**
- n_play_by_play_rows: **444615**
- n_player_boxscore_rows: **23774**
- n_recaps: **915**
- n_recap_paragraphs: **6176**
- n_players: **557**
- n_teams: **30**
- date_min: **2025-10-21 23:30:00+00:00**
- date_max: **2026-03-03 03:00:00+00:00**
- avg_plays_per_game: **485.92**
- avg_box_rows_per_game: **25.98**
- avg_recap_paragraphs_per_game: **6.75**

## Observaciones

- El corpus combina datos tabulares, secuenciales y narrativos.
- `play_by_play` permite responder preguntas temporales o sobre eventos.
- `player_boxscores` permite responder preguntas estadísticas sobre jugadores.
- `recaps` y `recap_paragraphs` permiten responder preguntas abiertas con recuperación textual.
- Las distribuciones por equipo, posición y tipo de evento ayudan a detectar sesgos de cobertura.