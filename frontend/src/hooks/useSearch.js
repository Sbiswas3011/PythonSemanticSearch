import { useState, useCallback, useRef, useEffect } from "react";
import { searchPhotos, searchPhotosByImage, searchPhotosById } from "../api";

export function useSearch(setText) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [searchId, setSearchId] = useState(null);
  const requestId = useRef(0); // ignore responses from outdated searches
  const imageRef = useRef(null);

  useEffect(() => {
    window.history.replaceState(
      { type: "home" },
      "",
      window.location.href
    );
  }, []);

  const run = useCallback(async (q, offset, dim = 0, image = null, searchId = null, saveHistory = true, filters = null) => {
    const id = ++requestId.current;
    setLoading(true);
    setError(null);

    try {
      let data;

      if (searchId) {
        data = await searchPhotosById(searchId, offset, filters);
      } else if (image) {
        data = await searchPhotosByImage(image, offset, dim, filters);
      } else {
        data = await searchPhotos(q, offset, dim, filters);
      }

      if (id !== requestId.current) return;

      setTotal(data.total);
      const resultSearchId = data.search_id || searchId || null;
      setSearchId(resultSearchId);

      if (offset === 0 && resultSearchId && saveHistory) {
        window.history.pushState(
          { searchId: resultSearchId, query: q, dim },
          "",
          window.location.href
        );
      }

      setResults((prev) =>
        offset === 0 ? data.results : [...prev, ...data.results],
      );
    } catch (e) {
      if (id === requestId.current) setError(e.message);
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }, []);


  useEffect(() => {
    const handlePopState = (event) => {
      console.log("POPSTATE:", event.state);

      const state = event.state;

      if (state?.searchId) {
        setQuery(state.query || "");
        setText(state.query || "");
        setResults([]);
        setTotal(0);

        run(state.query || "", 0, state.dim, null, state.searchId, false);
      } else if (state?.type === "home") {
        // Return to initial search screen
        requestId.current++; // invalidate pending requests
        setQuery("");
        setText("");
        setResults([]);
        setTotal(0);
        setSearchId(null);
        setError(null);
        setLoading(false);
      }
    };

    window.addEventListener("popstate", handlePopState);

    return () => window.removeEventListener("popstate", handlePopState);
  }, [run]);

  const search = useCallback(
    (text, dim, filters) => {
      const q = text.trim();
      if (!q) return;
      setQuery(q);
      setResults([]);
      setTotal(0);
      window.scrollTo(0, 0);
      run(q, 0, dim, null, null, true, filters);
    },
    [run],
  );

  const searchImage = useCallback(
    (file, dim, filters) => {
      if (!file) return;

      imageRef.current = file;
      setText("");
      setQuery("");
      setResults([]);
      setTotal(0);
      window.scrollTo(0, 0);
      run("", 0, dim, file, null, true, filters);
    },
    [run],
  );

  const loadMore = useCallback((dim, filters) => {
    if (loading || results.length >= total) return;
    // run(query, results.length, imageRef.current);
    console.log("searchId in loadMore:", searchId);
    run(query, results.length, dim, null, searchId, false, filters);
  }, [loading, results.length, total, query, searchId, run]);

  return {
    query,
    results,
    total,
    loading,
    error,
    searchId,
    search,
    loadMore,
    searchImage,
  };
}
