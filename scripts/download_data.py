"""Download the Bitstamp bars and check that the rows used in the study are unchanged."""
from esnbtc import data, experiment as ex


def main():
    cfg = ex.load_config()
    path = data.download(cfg)
    found = data.fingerprint(data.load_bars(cfg["data_file"]), *cfg["data_rows"])
    print("data file:", path.relative_to(data.ROOT))
    if found == cfg["data_sha256"]:
        print("rows used in the study: identical")
    else:
        print("rows used in the study differ from the original run, expect small differences")
        print("expected", cfg["data_sha256"])
        print("found   ", found)


if __name__ == "__main__":
    main()
