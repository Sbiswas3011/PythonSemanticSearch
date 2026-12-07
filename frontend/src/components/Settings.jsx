import { useState, useEffect, useRef } from "react";
import { FiSettings, FiActivity, FiClock, FiChevronDown } from "react-icons/fi";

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

export default function Settings({
  filters,
  setFilters,
  filterOptions,
  latestApiHit,
  recentSearches = [],
}) {
  const [showJson, setShowJson] = useState(false);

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

  function NumericInput({ label, value, onChange }) {
    return (
      <label className="settings-field">
        <span>{label}</span>
        <input
          type="text"
          inputMode="numeric"
          value={value ?? ""}
          onChange={(e) => {
            onChange(e.target.value.replace(/\D/g, ""));
          }}
        />
      </label>
    );
  }

  const renderSelect = (label, key, options = []) => (
    <SearchableSelect
      label={label}
      options={options}
      value={filters[key] ?? []}
      onChange={(value) => updateFilter(key, value)}
    />
  );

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
            <label className="settings-field">
              <NumericInput
                label="Result limit"
                value={filters.limit}
                onChange={(value) => updateFilter("limit", value)}
              />
            </label>

            {renderSelect("Drive ID", "drive_id", filterOptions.drive_id)}
            {renderSelect("Extension", "extension", filterOptions.extension)}
            {renderSelect("Model", "model", filterOptions.model)}
            {renderSelect(
              "Serial number",
              "serial_number",
              filterOptions.serial_number,
            )}
            {renderSelect("Status", "status", filterOptions.status)}
            {renderSelect("Tracking", "tracking", filterOptions.tracking)}
          </div>

          {/* DATE FILTER */}
          <div className="settings-date">
            <h3>Date filter</h3>

            <div className="date-filter-options">
              {["any", "before", "after", "on", "between"].map((item) => (
                <button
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
                      onClick={(e) => e.currentTarget.showPicker()}
                    />
                  </label>

                  <label>
                    To
                    <input
                      type="date"
                      min={capture_datetime.startDate || undefined}
                      value={capture_datetime.endDate}
                      onChange={(e) => updateDate("endDate", e.target.value)}
                      onClick={(e) => e.currentTarget.showPicker()}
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
                    onClick={(e) => e.currentTarget.showPicker()}
                  />
                </label>
              ))}
          </div>
        </section>

        {/* LATEST API HIT */}
        <section className="settings-section">
          <div className="settings-section-heading">
            <h3>
              <FiActivity /> Latest API hit
            </h3>
            {latestApiHit && (
              <span className="api-status">
                {latestApiHit.status ?? "Unknown"}
              </span>
            )}
          </div>

          {latestApiHit ? (
            <>
              <div className="api-hit-info">
                <span>
                  {latestApiHit.method || "POST"}{" "}
                  {latestApiHit.endpoint || "/search"}
                </span>
                <span>
                  {latestApiHit.timestamp
                    ? new Date(latestApiHit.timestamp).toLocaleTimeString()
                    : "Just now"}
                </span>
              </div>

              <div className="api-timing">
                <div className="timing-total">
                  <span>Total</span>
                  <strong>{latestApiHit.timings?.total ?? "—"} ms</strong>
                </div>

                {Object.entries(latestApiHit.timings || {})
                  .filter(([key]) => key !== "total")
                  .map(([key, value]) => (
                    <div className="timing-item" key={key}>
                      <span>{key.replaceAll("_", " ")}</span>
                      <strong>{value} ms</strong>
                    </div>
                  ))}
              </div>

              <button
                className="json-toggle"
                onClick={() => setShowJson(!showJson)}
              >
                Raw response / timings
                <FiChevronDown />
              </button>

              {showJson && (
                <pre className="api-json">
                  {JSON.stringify(latestApiHit, null, 2)}
                </pre>
              )}
            </>
          ) : (
            <p className="settings-empty">No API requests captured yet.</p>
          )}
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
            recentSearches.map((item, index) => (
              <div className="recent-search" key={item.id ?? index}>
                <div className="recent-search-top">
                  <strong>{item.query || "Image search"}</strong>
                  <span>
                    {item.timestamp
                      ? new Date(item.timestamp).toLocaleTimeString()
                      : ""}
                  </span>
                </div>

                <p>
                  {item.filters
                    ? Object.entries(item.filters)
                        .filter(([, value]) => value !== "" && value != null)
                        .map(
                          ([key, value]) =>
                            `${key}: ${
                              typeof value === "object"
                                ? JSON.stringify(value)
                                : value
                            }`,
                        )
                        .join(" · ")
                    : "No filters recorded"}
                </p>
              </div>
            ))
          ) : (
            <p className="settings-empty">No recent searches yet.</p>
          )}
        </section>
      </div>
    </div>
  );
}
