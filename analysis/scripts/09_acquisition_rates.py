import csv
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from movie_collections import METADATA_DIR

SCRIPT_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = SCRIPT_DIR.parent / "data" / "analysis_outputs"
R_SCRIPT = SCRIPT_DIR / "09_acquisition_rates.R"

POPULAR_FILES = ["movie_metadata - Variety 1922-1979.tsv", "movie_metadata - BOM 1980-2025.tsv"]
PRESTIGE_FILE = "movie_metadata - Prestige.tsv"
CANON_FILES = {
    "AFI 100": "movie_metadata - AFI 100.tsv",
    "BFI all time": "movie_metadata - BFI all time.tsv",
    "BFI directors": "movie_metadata - BFI directors.tsv",
    "NYT 21st c.": "movie_metadata - NYT 21c.tsv",
}
INDIE_FILE = "movie_metadata - American Independent.tsv"
AGGREGATE_FILE = "movie_metadata - Aggregate.tsv"
TOP_N = 50
COLLECTIONS = ["popular", "prestige", "indie"]


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def as_int(x):
    try:
        return int(str(x).strip())
    except ValueError:
        return None


def decade(year):
    return year // 10 * 10


def load(meta):
    """Return acquired imdb set and {collection: {imdb: year}} of listed films."""
    p = lambda name: os.path.join(meta, name)
    acquired = {r["imdb"].strip() for r in read_tsv(p(AGGREGATE_FILE)) if r["imdb"].strip()}

    popular = {}
    popular_by_year = defaultdict(list)  # list year -> imdb id of each top-N place
    for name in POPULAR_FILES:
        for r in read_tsv(p(name)):
            rank, year, imdb = as_int(r["rank"]), as_int(r["year"]), r["imdb"].strip()
            if rank is None or year is None or not imdb or rank > TOP_N:
                continue
            popular[imdb] = min(year, popular.get(imdb, year))
            popular_by_year[year].append(imdb)

    prestige, prestige_noms, sources = {}, {}, defaultdict(set)
    for r in read_tsv(p(PRESTIGE_FILE)):
        imdb, year = r["imdb"].strip(), as_int(r["year"])
        if imdb and year is not None:
            prestige[imdb] = year
            prestige_noms[imdb] = as_int(r["number of nominations"]) or 0
            sources["Award nominations"].add(imdb)
    for label, name in CANON_FILES.items():
        for r in read_tsv(p(name)):
            imdb, year = r["imdb"].strip(), as_int(r["year"])
            if imdb and year is not None:
                prestige.setdefault(imdb, year)
                sources[label].add(imdb)

    indie, indie_volume = {}, {}
    for r in read_tsv(p(INDIE_FILE)):
        imdb, year = r["imdb"].strip(), as_int(r["year"])
        if imdb and year is not None:
            indie[imdb] = year
            indie_volume[imdb] = r.get("confirmed_volume", "").strip()

    listed = {"popular": popular, "prestige": prestige, "indie": indie}
    extras = {"prestige_noms": prestige_noms, "sources": sources, "indie_volume": indie_volume,
              "popular_by_year": popular_by_year}
    return acquired, listed, extras


def rate_str(a, n):
    return f"{a}/{n} ({a / n:.0%})" if n else "--"


def main(meta, out_prefix):
    acquired, listed, extras = load(meta)

    # --- overall -----------------------------------------------------------
    print("Overall")
    print(f"  {'collection':<10} {'listed':>7} {'acquired':>9} {'rate':>6}")
    for c in COLLECTIONS:
        n, a = len(listed[c]), len(set(listed[c]) & acquired)
        print(f"  {c:<10} {n:>7,} {a:>9,} {a / n:>6.1%}")
    all_listed = set().union(*map(set, listed.values()))
    print(f"  {'any':<10} {len(all_listed):>7,} {len(all_listed & acquired):>9,} "
          f"{len(all_listed & acquired) / len(all_listed):>6.1%}")
    places = [i for ids in extras["popular_by_year"].values() for i in ids]
    n_places_acq = sum(i in acquired for i in places)
    print(f"  {'popular top-' + str(TOP_N) + ' places':<10} {len(places):>7,} {n_places_acq:>9,} "
          f"{n_places_acq / len(places):>6.1%}")
    unlisted = acquired - all_listed
    if unlisted:
        print(f"  (acquired but on no list: {len(unlisted)} -- {', '.join(sorted(unlisted))})")

    # --- per decade ----------------------------------------------------------
    counts = {c: defaultdict(lambda: [0, 0]) for c in COLLECTIONS}  # decade -> [acquired, listed]
    for year, ids in extras["popular_by_year"].items():  # popular: top-N places
        d = counts["popular"][decade(year)]
        d[1] += len(ids)
        d[0] += sum(i in acquired for i in ids)
    for c in ("prestige", "indie"):  # films, by release decade
        for imdb, year in listed[c].items():
            d = counts[c][decade(year)]
            d[1] += 1
            d[0] += imdb in acquired
    decades = sorted(set().union(*[counts[c].keys() for c in COLLECTIONS]))

    print("\nAcquired / listed by decade (popular: top-50 places; prestige, indie: films)")
    print(f"  {'decade':<7}" + "".join(f"{c:>20}" for c in COLLECTIONS))
    for d in decades:
        print(f"  {d}s  " + "".join(f"{rate_str(*counts[c][d]) if d in counts[c] else '--':>20}"
                                    for c in COLLECTIONS))

    # --- prestige detail -------------------------------------------------------
    print("\nPrestige by source list (a film can be on several)")
    for label, ids in extras["sources"].items():
        print(f"  {label:<18} {rate_str(len(ids & acquired), len(ids))}")
    print("\nPrestige (award-nominated films) by number of nominations")
    by_noms = defaultdict(lambda: [0, 0])
    for imdb, n in extras["prestige_noms"].items():
        k = min(n, 5)
        by_noms[k][1] += 1
        by_noms[k][0] += imdb in acquired
    for k in sorted(by_noms):
        print(f"  {str(k) + ('+' if k == 5 else ''):<4} {rate_str(*by_noms[k])}")

    # --- indie detail --------------------------------------------------------
    print("\nIndie by directory volume")
    by_vol = defaultdict(lambda: [0, 0])
    for imdb, v in extras["indie_volume"].items():
        by_vol[v][1] += 1
        by_vol[v][0] += imdb in acquired
    for v in sorted(by_vol):
        print(f"  vol. {v:<3} {rate_str(*by_vol[v])}")

    # --- outputs ---------------------------------------------------------------
    with open(out_prefix + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["decade"] + [f"{c}_{k}" for c in COLLECTIONS for k in ("acquired", "listed", "rate")])
        for d in decades:
            row = [d]
            for c in COLLECTIONS:
                a, n = counts[c].get(d, (0, 0))
                row += [a, n, f"{a / n:.4f}" if n else ""]
            w.writerow(row)

    def tex_cell(c, d):
        if d not in counts[c]:
            return "--"
        a, n = counts[c][d]
        return f"{a} / {n} ({100 * a / n:.0f}\\%)"

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{l" + "r" * len(COLLECTIONS) + "}",
        r"\toprule",
        "Decade & " + " & ".join(c.capitalize() for c in COLLECTIONS) + r" \\",
        r"\midrule",
    ]
    for d in decades:
        lines.append(f"{d}s & " + " & ".join(tex_cell(c, d) for c in COLLECTIONS) + r" \\")
    lines.append(r"\midrule")
    def tex_total(c):
        a = sum(v[0] for v in counts[c].values())
        n = sum(v[1] for v in counts[c].values())
        return f"{a} / {n} ({100 * a / n:.0f}\\%)"
    lines.append("Total & " + " & ".join(tex_total(c) for c in COLLECTIONS) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Acquired / listed by the selection criteria for each collection,"
        r" by decade. Popular: places in each year's top " + str(TOP_N) +
        r" at the box office (a film in the top " + str(TOP_N) + r" in several years"
        r" counts in each); prestige:"
        r" award-nominated films and films on the AFI, BFI and NYT lists (decade of"
        r" release); independent: all films in the \emph{Directory of World Cinema:"
        r" American Independent}, vols.\ 1--2 (decade of release).}",
        r"\label{tab:acquisition}",
        r"\end{table}",
    ]
    with open(out_prefix + ".tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    by_year = {"popular": extras["popular_by_year"]}
    for c in ("prestige", "indie"):
        groups = defaultdict(set)
        for imdb, year in listed[c].items():
            groups[year].add(imdb)
        by_year[c] = groups
    written = []
    for c in COLLECTIONS:
        path = os.path.join(os.path.dirname(out_prefix), f"acquisition_{c}_by_year.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["year", "acquired", "listed", "rate", "source"])
            for y in sorted(by_year[c]):
                ids = by_year[c][y]
                a = sum(i in acquired for i in ids)
                source = ("Variety" if y < 1980 else "Box Office Mojo") if c == "popular" else ""
                w.writerow([y, a, len(ids), f"{a / len(ids):.4f}", source])
        written.append(path)
    print(f"\nWrote {out_prefix}.csv, {out_prefix}.tex and:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    metadata_dir = sys.argv[1] if len(sys.argv) > 1 else str(METADATA_DIR)
    if len(sys.argv) > 2:
        main(metadata_dir, sys.argv[2])
    else:
        INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
        main(metadata_dir, str(INTERMEDIATE_DIR / "acquisition_by_decade"))
        if shutil.which("Rscript") is None:
            sys.exit(
                f"Rscript not found on PATH -- the tables are written, but the figures "
                f"need R. Install R (with ggplot2) and run: Rscript {R_SCRIPT}"
            )
        subprocess.run(["Rscript", str(R_SCRIPT)], check=True)
