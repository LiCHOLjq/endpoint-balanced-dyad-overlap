# Full-log bounds from endpoint subset sums

Run the following command in this directory with Python 3.10 or later. It requires only the standard library. It rewrites the JSON summary in this directory.

~~~sh
python analyze.py
~~~

The program aggregates every event in the four compressed inputs by ordered sender–recipient pair. It compares these multiplicities with the dyad tables, verifies the archived input and witness SHA-256 hashes, and checks every cell, endpoint and global quota in the original and repaired allocations. It uses the individual minority minima verified in the release's independent audit. A separate enumeration checks the derived bound on all 625 labeled two-by-two tables with cell counts in 0 through 4. The real-data run examines every endpoint using exact integer subset sums.

## Certificate

From the artifact root, run `python review_bounds/audit_diagnostics.py` with the
pinned research environment to reproduce [diagnostics.json](diagnostics.json).
The script counts visits to the original budget-exceeded branch while checking
the production certificate against each archived result. It also removes the
bridges from each exactly-twice cohort and compares the archived optimal join
with the parity bound within each remaining component.

For a role with degree $d$, write $l=\sum q_e$ and $h=\sum(w_e-q_e)$ over its incident compulsory dyads only. Suppose every other incident dyad stays intact. Its contribution to A must then be a subset sum $s$ of the remaining multiplicities. The role with its smaller target $t=\lfloor d/2\rfloor$ can meet the quota in this relaxation only if $t-h\le s\le t-l$. Testing the smaller target suffices for a single role because complementing all its counts maps one target to the other. Taking the compulsory edges' ranges independently can admit locally consistent values that are globally incompatible. Failure of this test therefore certifies the need for an **additional noncompulsory** split. Passing it leaves joint feasibility unresolved.

Let $R$ contain the roles that fail. Draw an edge between two such roles when their dyad exists, has multiplicity at least two and lies outside $F$. If each role chooses an incident additional split in an admissible allocation, edges chosen twice form a matching. Writing $\nu$ for the largest matching size, at least $|R|-\nu$ different additional split dyads are needed. The strengthened lower bound is the maximum of the original certificate and $|F|+|R|-\nu$.

## Output

The dataset entries in [structure.json](structure.json) use the artifact's original log IDs. Each includes both certificates, all required role IDs, every eligible sender–recipient connection between them, a maximum matching, both feasible counts, the termination reason and a breakdown of the repaired allocation. The field old_lower reproduces the original full-log lower bound. The fields final_lower, final_upper and unresolved_width give the strengthened lower bound, the archived repaired count and their difference, respectively.

| Log | Individually compulsory | Old lower | Required senders, recipients | Matching | New lower | Witness | Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CollegeMsg | 295 | 295 | 2, 3 | 0 | 300 | 342 | 42 |
| EU email | 336 | 345 | 9, 4 | 1 | 348 | 767 | 419 |
| MathOverflow | 315 | 315 | 0, 0 | 0 | 315 | 315 | 0 |
| MOOC | 54 | 67 | 13, 0 | 0 | 67 | 122 | 55 |

In EU email, all three eligible connections between required roles share recipient 925. The original calculation added ten to the 335 locally dominant dyads, or nine above the 336 globally compulsory identities. Requiring every compulsory dyad to lie within its certified range also exposes constraints at senders 15 and 424. The revised bound adds twelve to the full compulsory set. Across all EU email dyads outside that set, the best archived allocation splits 431. Of those, 411 meet no required role, 19 meet one and one meets two. These counts locate the splits in one feasible assignment. Whether further splits can be removed together remains open.

The EU email repair reached its 45-second budget. It tried moves with zero and one adjacent intact dyad switching folds. Its 83 successful moves reduced the upper bound by 84. It executed zero two-neighbor trials. MOOC also reached its time budget before a two-neighbor trial. CollegeMsg exhausted the specified one-target neighborhood. The code caps the number of neighboring candidates and requires strict improvements. MathOverflow attained the known lower bound.
