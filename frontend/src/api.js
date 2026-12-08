const API_BASE = import.meta.env.VITE_API_BASE;

export const apiUrl = (path) => `${API_BASE}${path}`;
export const imgUrl = (id) => apiUrl("/img/" + encodeURIComponent(id));

export async function searchPhotos(q, offset, dim = 0, filters = null) {
  const res = await fetch(apiUrl("/search"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      q,
      offset,
      dim,
      filters: filters ?? {},
    }),
  });

  if (!res.ok) throw new Error("Search failed (" + res.status + ")");
  return res.json();
}

export async function correctEmbedding(payload) {
  const res = await fetch(apiUrl("/correct"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Correction failed");
  return data;
}

export async function searchPhotosByImage(file, offset = 0, dim = 0, filters = null) {

  const formData = new FormData();
  formData.append("image", file);
  formData.append("offset", offset);
  formData.append("dim", dim);
  formData.append("filters", JSON.stringify(filters ?? {}));

  const response = await fetch(apiUrl("/search"), {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error("Image search failed");
  }

  return response.json();
}

export async function searchPhotosById(searchId, offset) {
  const formData = new FormData();
  formData.append("search_id", searchId);
  formData.append("offset", String(offset));

  const response = await fetch(`${API_BASE}/search`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error("Image search expired or failed");
  }

  return response.json();
}

export async function getFilterOptions() {
  const res = await fetch(apiUrl("/filters"));

  if (!res.ok) {
    throw new Error("Failed to load filters (" + res.status + ")");
  }

  return res.json();
}

export async function getRecentSearches(limit = 3) {
  const res = await fetch(apiUrl("/search-logs/recent?limit=" + limit));

  if (!res.ok) {
    throw new Error("Failed to load recent searches (" + res.status + ")");
  }

  return res.json();
}

export async function checkApiConnection() {
  try {
    const response = await fetch(apiUrl("/health"), {
      method: "GET",
      mode: "cors",
      signal: AbortSignal.timeout(1000),
    });

    return response.ok;
  } catch (error) {
    console.error("API connection failed:", error);
    return false;
  }
}
