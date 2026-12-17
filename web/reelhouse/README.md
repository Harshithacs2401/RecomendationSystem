# Reelhouse

A streaming-style demo front end for the recommender. Viewer profiles, top picks, "because you loved" rows, watch history, genre shelves, search and "more like this" are all filled from the trained MovieLens models. Nothing plays; there is no video.

## Run it

`data.json` is not in the repository because it contains MovieLens ratings, which GroupLens does not allow to be redistributed. Build it locally:

1. Run the MovieLens benchmark pipeline (convert, preprocess, train) as described in [ArchitectureDocumentation/benchmarking/README.md](../../ArchitectureDocumentation/benchmarking/README.md).
2. Build the app data:
   ```bash
   python web/reelhouse/build_data.py ArchitectureDocumentation/model-parameters/movielens.yaml <path>/ml-latest-small/movies.csv web/reelhouse/data.json
   ```
3. Serve the folder and open http://localhost:8080:
   ```bash
   python -m http.server 8080 --directory web/reelhouse
   ```

The page needs a web server; opening `index.html` directly from disk blocks the data request.

## Notes

- Viewer names are made up and assigned deterministically; they do not identify real MovieLens raters.
- Posters are drawn from each film's genre, because MovieLens has no artwork.
- "My list" and "Viewed in Reelhouse" are saved in the browser's local storage only.
