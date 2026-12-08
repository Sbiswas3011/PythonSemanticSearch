import { useState, useEffect, useRef } from "react";
import { FiActivity, FiClock, FiChevronDown } from "react-icons/fi";
import { imgUrl } from "../api.js";
import Lightbox, { PLACEHOLDER } from "./Lightbox.jsx";

const DEFAULT_DATE = {
  condition: "any",
  startDate: "",
  endDate: "",
  date: "",
};

const DEFAULT_FILTERS = {
  limit: 24,
  drive_id: [],
  extension: [],
  model: [],
  serial_number: [],
  status: [],
  tracking: [],
  capture_datetime: DEFAULT_DATE,
};

function NumericInput({ label, value, onChange }) {
  return (
    <div className="settings-field searchable-select">
      <div className="searchable-select-heading">
        <span>{label}</span>
      </div>

      <div className="searchable-select-control">
        <input
          type="text"
          inputMode="numeric"
          value={value ?? ""}
          onChange={(e) => onChange(e.target.value.replace(/\D/g, ""))}
        />
      </div>
    </div>
  );
}

function SearchableSelect({ label, options = [], value = [], onChange }) {
  const [query, setQuery] = useState("");
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef(null);

  const selected = Array.isArray(value) ? value : value ? [value] : [];

  const filteredOptions = options.filter((option) => {
    const matchesQuery = String(option)
      .toLowerCase()
      .includes(query.toLowerCase());

    return matchesQuery && !selected.includes(option);
  });

  // Close dropdown when clicking outside.
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target)
      ) {
        setIsOpen(false);
      }
    };

    document.addEventListener("mousedown", handleClickOutside);

    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
    };
  }, []);

  const addOption = (option) => {
    onChange([...selected, option]);
    setQuery("");
  };

  const removeOption = (option) => {
    onChange(selected.filter((item) => item !== option));
  };

  // Highlight the matching substring.
  const highlightMatch = (option) => {
    if (!query.trim()) return option;

    const escapedQuery = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const parts = String(option).split(new RegExp(`(${escapedQuery})`, "gi"));

    return parts.map((part, index) =>
      part.toLowerCase() === query.toLowerCase() ? (
        <mark key={index}>{part}</mark>
      ) : (
        part
      ),
    );
  };

  return (
    <div className="settings-field searchable-select" ref={containerRef}>
      <div className="searchable-select-heading">
        <span>{label}</span>

        <div className="selected-options">
          {selected.map((option) => (
            <span
              className="selected-option"
              key={option}
              onClick={() => removeOption(option)}
              title="Click to remove"
            >
              {option}
            </span>
          ))}
        </div>
      </div>

      <div
        className="searchable-select-control"
        onClick={() => setIsOpen(true)}
      >
        <input
          type="text"
          value={query}
          placeholder="Search options..."
          onChange={(e) => {
            setQuery(e.target.value);
            setIsOpen(true);
          }}
          onFocus={() => setIsOpen(true)}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setIsOpen(false);
            }

            if (e.key === "Enter" && filteredOptions.length > 0) {
              e.preventDefault();
              addOption(filteredOptions[0]);
            }
          }}
          role="combobox"
          aria-expanded={isOpen}
          aria-autocomplete="list"
        />

        <FiChevronDown
          className={`searchable-select-arrow ${isOpen ? "open" : ""}`}
          onClick={(e) => {
            e.stopPropagation();
            setIsOpen((prev) => !prev);
          }}
        />
      </div>

      {isOpen && (
        <div className="searchable-select-dropdown" role="listbox">
          {filteredOptions.length > 0 ? (
            filteredOptions.map((option) => (
              <button
                type="button"
                key={option}
                role="option"
                aria-selected="false"
                onClick={() => addOption(option)}
              >
                {highlightMatch(option)}
              </button>
            ))
          ) : (
            <div className="searchable-select-empty">
              {query ? "No matching options" : "No more options"}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function Settings({
  filters,
  setFilters,
  filterOptions = {},
  recentSearches = [],
  onRerun,
  onClose,
}) {
  // const [showJson, setShowJson] = useState(false);
  const [lightbox, setLightbox] = useState(null); // { photo, query }
  const [selectedId, setSelectedId] = useState(null);

  const selectedLog =
    recentSearches.find((item) => item.id === selectedId) ??
    recentSearches[0] ??
    null;

  const capture_datetime = filters.capture_datetime || DEFAULT_DATE;

  const updateFilter = (key, value) => {
    setFilters((prev) => ({ ...prev, [key]: value }));
  };

  const updateDate = (key, value) => {
    setFilters((prev) => ({
      ...prev,
      capture_datetime: {
        ...(prev.capture_datetime || DEFAULT_DATE),
        [key]: value,
      },
    }));
  };

  const resetFilters = () => setFilters(DEFAULT_FILTERS);

  const renderSelect = (label, key, options = []) => (
    <SearchableSelect
      label={label}
      options={options}
      value={filters[key] ?? []}
      onChange={(value) => updateFilter(key, value)}
    />
  );

  const runAction = (item) => {
    const nextFilters = item.filters || {};
    setFilters(nextFilters); // updates the settings UI
    onRerun?.(item, nextFilters); // runs the search with the values directly
    onClose?.(); // closes settings
  };

  const handleItemClick = (item) => {
    if (selectedId === item.id)
      runAction(item); // click the selected item again
    else setSelectedId(item.id);
  };

  return (
    <div className="settings-page">
      <div className="settings-header">
        <h2>Search Settings</h2>
        <p>Configure search and inspect activity</p>
      </div>

      <div className="settings-content">
        {/* SEARCH FILTERS */}
        <section className="settings-section">
          <div className="settings-section-heading">
            <h3>Search filters</h3>
            <span>Applied to next search</span>
          </div>

          <div className="settings-fields">
            <NumericInput
              label="Result limit"
              value={filters.limit}
              onChange={(value) => updateFilter("limit", value)}
            />

            {renderSelect("Drive ID", "drive_id", filterOptions.drive_id)}
            {renderSelect("Extension", "extension", filterOptions.extension)}
            {renderSelect("Model", "model", filterOptions.model)}
            {renderSelect("Status", "status", filterOptions.status)}
            {renderSelect("Tracking", "tracking", filterOptions.tracking)}
          </div>

          {/* DATE FILTER */}
          <div className="settings-date">
            <h3>Date filter</h3>

            <div className="date-filter-options">
              {["any", "before", "after", "on", "between"].map((item) => (
                <button
                  type="button"
                  key={item}
                  className={
                    capture_datetime.condition === item ? "active" : ""
                  }
                  onClick={() => updateDate("condition", item)}
                >
                  {item.charAt(0).toUpperCase() + item.slice(1)}
                </button>
              ))}
            </div>

            {capture_datetime.condition !== "any" &&
              (capture_datetime.condition === "between" ? (
                <div className="settings-date-inputs">
                  <label>
                    From
                    <input
                      type="date"
                      value={capture_datetime.startDate}
                      onChange={(e) => updateDate("startDate", e.target.value)}
                      onClick={(e) => e.currentTarget.showPicker?.()}
                    />
                  </label>

                  <label>
                    To
                    <input
                      type="date"
                      min={capture_datetime.startDate || undefined}
                      value={capture_datetime.endDate}
                      onChange={(e) => updateDate("endDate", e.target.value)}
                      onClick={(e) => e.currentTarget.showPicker?.()}
                    />
                  </label>
                </div>
              ) : (
                <label className="settings-field">
                  <span>
                    {capture_datetime.condition === "before"
                      ? "Before date"
                      : capture_datetime.condition === "after"
                        ? "After date"
                        : "Select date"}
                  </span>
                  <input
                    type="date"
                    value={capture_datetime.date}
                    onChange={(e) => updateDate("date", e.target.value)}
                    onClick={(e) => e.currentTarget.showPicker?.()}
                  />
                </label>
              ))}
          </div>

          <div className="settings-actions">
            <button
              type="button"
              className="reset-button"
              onClick={resetFilters}
            >
              Reset filters
            </button>
          </div>
        </section>

        {/* RECENT SEARCHES */}
        <section className="settings-section">
          <div className="settings-section-heading">
            <h3>
              <FiClock /> Recent searches
            </h3>
            <span>Last {recentSearches.length}</span>
          </div>

          {recentSearches.length ? (
            recentSearches.map((item, index) => {
              const activeFilters = Object.entries(item.filters || {}).filter(
                ([key, value]) =>
                  value !== "" &&
                  value != null &&
                  !(Array.isArray(value) && value.length === 0) &&
                  !(key === "capture_datetime" && value.condition === "any"),
              );

              return (
                <div className="recent-search" key={item.id ?? index}>
                  <div className="recent-search-top">
                    <span>Search type: {item.type || "search"}</span>
                    <span>
                      {item.created_at
                        ? new Date(item.created_at).toLocaleTimeString()
                        : ""}
                    </span>
                  </div>

                  <div className="recent-search-body">
                    <img
                      className="recent-search-thumb"
                      src={
                        item.first_image_id
                          ? imgUrl(item.first_image_id)
                          : PLACEHOLDER
                      }
                      alt={item.first_image_id ? "" : "Image not available"}
                      loading="lazy"
                      title={
                        item.first_image_id
                          ? "Click to enlarge"
                          : "Image not available"
                      }
                      onClick={() =>
                        setLightbox({
                          photo: { id: item.first_image_id },
                          query: item.query,
                        })
                      }
                      onError={(e) => {
                        e.currentTarget.onerror = null; // prevents a loop if the placeholder itself fails
                        e.currentTarget.src = PLACEHOLDER;
                      }}
                    />
                    <div
                      className={`recent-search-details ${
                        selectedLog?.id === item.id ? "selected" : ""
                      }`}
                      role="button"
                      tabIndex={0}
                      onClick={() => handleItemClick(item)}
                    >
                      {item.type !== "Image" && item.query && (
                        <div className="recent-search-query">{item.query}</div>
                      )}

                      {item.confidence != null && (
                        <div className="recent-search-confidence">
                          Confidence {(item.confidence * 100).toFixed(1)}%
                        </div>
                      )}

                      {item.dimension != null && (
                        <div className="recent-search-confidence">
                          Dimension: {item.dimension}D
                        </div>
                      )}

                      <p className="recent-search-filters">
                        {activeFilters.length
                          ? activeFilters
                              .map(
                                ([key, value]) =>
                                  `${key}: ${typeof value === "object" ? JSON.stringify(value) : value}`,
                              )
                              .join(" · ")
                          : "No filters"}
                      </p>
                    </div>
                  </div>
                </div>
              );
            })
          ) : (
            <p className="settings-empty">No recent searches yet.</p>
          )}
        </section>

        {/* SELECTED LOG */}
        <section className="settings-section">
          <div className="settings-section-heading">
            <h3>
              <FiActivity /> Search log
            </h3>
            {selectedLog && (
              <span className="api-status">
                {selectedLog.status ?? "Unknown"}
              </span>
            )}
          </div>

          {selectedLog ? (
            <>
              <div className="api-hit-info">
                <span>
                  {selectedLog.method || "POST"}{" "}
                  {selectedLog.endpoint || "/search"}
                </span>
                <span>
                  {selectedLog.created_at
                    ? new Date(selectedLog.created_at).toLocaleTimeString()
                    : ""}
                </span>
              </div>

              <pre className="api-json">
                {JSON.stringify(selectedLog, null, 2)}
              </pre>
            </>
          ) : (
            <p className="settings-empty">No searches logged yet.</p>
          )}
        </section>
      </div>
      <Lightbox
        photo={lightbox?.photo}
        query={lightbox?.query}
        dim={0}
        showCorrection={false}
        onClose={() => setLightbox(null)}
      />
    </div>
  );
}
