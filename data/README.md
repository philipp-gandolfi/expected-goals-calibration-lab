# Shot table

`shots.csv.gz` holds the 43,078 shot events of the public Wyscout match event dataset: the five 2017/18 leagues of England, France, Germany, Italy and Spain, the 2018 World Cup and the 2016 European Championship. `xglab derive` builds it from two original files.

| | |
|---|---|
| Dataset | Pappalardo, L., Massucco, E. *Soccer match event dataset.* figshare (2019). https://doi.org/10.6084/m9.figshare.c.4415000 |
| Paper | Pappalardo, L., Cintia, P., Rossi, A., Massucco, E., Ferragina, P., Pedreschi, D., Giannotti, F. A public data set of spatio-temporal match events in soccer competitions. *Scientific Data* 6, 236 (2019). https://doi.org/10.1038/s41597-019-0247-7 |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The paper states: "The data sets are released under the CC BY 4.0 License." The derived table stays under that license. |
| Original files | `events.zip`, 77,323,413 bytes, SHA-256 `877e015b716ffdeea18f04418e3f24fed307ed03c37ff305cabe1f47c4822a45`<br>`matches.zip`, 645,097 bytes, SHA-256 `c8f92bb7533e5c127e043cee764c991b5c25b4f5e70a65be931baae0b1765ce9` |
| Table checksum | SHA-256 of the uncompressed CSV, in [`shots.csv.sha256`](shots.csv.sha256) |

## Changes made

- Kept only shot events (`eventId` 10). Penalties and direct free kicks are separate event types in the dataset and are not included.
- Kept the event and match IDs, the competition, the match kickoff time in UTC from the matches file, the period, and the shot location (`x`, `y` of the first position).
- Derived two flags from the event tags: `header` (tag 403, head or body) and `goal` (tag 101).
- Sorted the rows by kickoff, match, period and time within the period.

No value was changed or estimated.

## Columns

| Column | Meaning |
|---|---|
| `event_id`, `match_id` | Wyscout IDs |
| `competition` | `England`, `France`, `Germany`, `Italy`, `Spain`, `World_Cup` or `European_Championship` |
| `kickoff_utc` | kickoff of the match, UTC |
| `period` | `1H`, `2H`, `E1` or `E2` |
| `x`, `y` | shot location in percent of the pitch, seen from the attacking side: `x` 100 is the opponent's goal line, `y` 50 the center of the pitch's width |
| `header` | 1 for a shot with the head or body |
| `goal` | 1 if the shot scored |

## Rebuild and compare

```sh
xglab fetch          # downloads both files from figshare and checks their SHA-256
xglab check-table    # rebuilds the table and compares it with shots.csv.sha256
```
