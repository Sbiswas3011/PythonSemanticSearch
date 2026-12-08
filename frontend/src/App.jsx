import { useState, useCallback, useEffect, useRef } from "react";
import { useSearch } from "./hooks/useSearch.js";
import {
  getFilterOptions,
  getRecentSearches,
  checkApiConnection,
} from "./api.js";
import SearchBar from "./components/SearchBar.jsx";
import PhotoCard from "./components/PhotoCard.jsx";
import Lightbox from "./components/Lightbox.jsx";
import Camera from "./components/Camera.jsx";
import Settings from "./components/Settings.jsx";

export default function App() {
  const [selected, setSelected] = useState(null);
  const closeBox = useCallback(() => setSelected(null), []);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const [apiUnavailable, setApiUnavailable] = useState(false);
  const [dim, setDim] = useState(0);
  const cameraRef = useRef(null);
  const [quality, setQuality] = useState("max");
  const [text, setText] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [filterOptions, setFilterOptions] = useState({});
  const [filters, setFilters] = useState({
    limit: 24,
    drive_id: [],
    extension: [],
    model: [],
    serial_number: [],
    status: [],
    tracking: [],
    capture_datetime: {
      condition: "any",
      startDate: "",
      endDate: "",
      date: "",
    },
  });

  const [recentSearches, setRecentSearches] = useState([]);
  useEffect(() => {
    if (apiUnavailable) return;

    const loadInitialData = async () => {
      const [filtersResult, recentResult] = await Promise.allSettled([
        getFilterOptions(),
        getRecentSearches(3),
      ]);

      if (filtersResult.status === "fulfilled") {
        setFilterOptions(filtersResult.value);
      } else {
        console.error("Failed to load filters:", filtersResult.reason);
      }

      if (recentResult.status === "fulfilled") {
        setRecentSearches(recentResult.value);
      } else {
        console.error("Failed to load recent searches:", recentResult.reason);
      }
    };

    loadInitialData();
  }, [apiUnavailable]);

  const {
    query,
    results,
    total,
    loading,
    error,
    search,
    loadMore,
    searchImage,
  } = useSearch(setText);

  let status = "";
  if (error) status = "Error: " + error;
  else if (loading && results.length === 0) status = "Searching...";
  else if (query)
    status = `Showing ${results.length} of ${total} for "${query}"`;

  const closeCamera = useCallback(() => {
    setCameraOpen(false);
  }, []);

  useEffect(() => {
    if (cameraOpen) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    document.body.style.overflow = cameraOpen || settingsOpen ? "hidden" : "";

    return () => {
      document.body.style.overflow = "";
    };
  }, [cameraOpen, settingsOpen]);

  useEffect(() => {
    if (cameraError) {
      alert("Unable to access camera: " + cameraError);
      setCameraError(null);
    }
  }, [cameraError]);

  useEffect(() => {
    let active = true;

    const check = async () => {
      const connected = await checkApiConnection();

      if (active) {
        setApiUnavailable((prev) => {
          const next = !connected;
          return prev === next ? prev : next;
        });
      }
    };

    check();

    const interval = setInterval(check, 5000);

    return () => {
      active = false;
      clearInterval(interval);
    };

    // setApiUnavailable(false);
  }, []);

  const EMBED_DIMS = [768, 512, 256, 128]; // must match the backend's EMBED_DIMS order

  const handleRerun = (item, itemFilters) => {
    const dimIndex = Math.max(0, EMBED_DIMS.indexOf(item.dimension));
    setDim(dimIndex);
    setText(item.query || "");

    if (!item.query) return; // image searches have no text, see below

    search(item.query, dimIndex, itemFilters, setRecentSearches);
  };

  console.log(settingsOpen);
  // console.log(filters.model);
  // console.log(filters.extension);
  // console.log(filters.drive_id);
  // console.log(filters.serial_number);
  // console.log(filters.status);
  // console.log(filters.tracking);
  return (
    <>
      {apiUnavailable ? (
        <div className="error">
          <p>Unable to connect to the API.</p>
          <p>
            Your browser may need you to approve the server certificate before
            using this app. Or the API server may be down.
          </p>

          <a
            href={`${import.meta.env.VITE_API_BASE}/health`}
            target="_blank"
            rel="noreferrer"
          >
            Open API and approve certificate if the API is up.
          </a>

          <p>
            After accepting the certificate, return here and refresh the page.
          </p>
        </div>
      ) : (
        <>
          <SearchBar
            onSearch={search}
            onImageSearch={searchImage}
            onOpenCamera={() => setCameraOpen(true)}
            dim={dim}
            setDim={setDim}
            text={text}
            setText={setText}
            filters={filters}
            setRecentSearches={setRecentSearches}
            onOpenSettings={() => setSettingsOpen((prev) => !prev)}
          />

          {settingsOpen && (
            <Settings
              // open={settingsOpen}
              onClose={() => setSettingsOpen(false)}
              filters={filters}
              setFilters={setFilters}
              filterOptions={filterOptions}
              recentSearches={recentSearches}
              onRerun={handleRerun}
            />
          )}

          {cameraOpen && (
            <div ref={cameraRef}>
              <Camera
                onImageSearch={searchImage}
                onClose={closeCamera}
                onError={setCameraError}
                dim={dim}
                quality={quality}
                setQuality={setQuality}
                filters={filters}
                setRecentSearches={setRecentSearches}
              />
            </div>
          )}

          <div id="status">{status}</div>

          <div id="grid">
            {results.map((r) => (
              <PhotoCard key={r.id} photo={r} onSelect={setSelected} />
            ))}
          </div>

          {results.length < total && (
            <button
              id="more"
              onClick={() => loadMore(dim, filters, setRecentSearches)}
              disabled={loading}
            >
              Load more
            </button>
          )}

          <Lightbox
            photo={selected}
            query={query}
            onClose={closeBox}
            dim={dim}
          />
        </>
      )}
    </>
  );
}
