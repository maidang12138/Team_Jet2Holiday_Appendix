# Data and cleaning

The Beike spreadsheet has 310,153 data rows. Removing 51,517 exact duplicates
and the union of 8,734 quality exclusions leaves 249,902 transactions.

Rules exclude invalid critical prices, areas, property uses, and dates,
zero prices, inconsistent prices or areas, and conflicting versions of the
same property on the same date. Rules overlap. The 608 price-conflict rows
belong to the 1,166 conflicting-version rows and are counted once.

Layout text produces bedroom, living-room, and bathroom counts. Missing bathroom
count becomes zero with a missingness flag. Floor text produces floor position
and total building floors. Interior area is interior usable floor space.
Orientation is removed.

Only missing elevator status can be inferred. Eligible peers have known status,
the same neighborhood ID, and area within 90% to 110% of the target area.
A strict positive majority yields an inferred elevator. Subway evidence is
propagated only when more than half of a neighborhood's records supply evidence.
Modeling uses original facility observations and rebuilds inference inside each
training fold. Source records, exclusion audits, and database backups are kept.

Chinese category values, schema identifiers, and historical artifact names
are retained for consistency with the original records and saved models.
