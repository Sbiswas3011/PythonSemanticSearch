import { useEffect, useState } from "react";
import { imgUrl } from "../api";
import CorrectionForm from "./CorrectionForm.jsx";

export const PLACEHOLDER =
  "data:image/svg+xml;utf8," +
  encodeURIComponent(`
    <svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480">
      <rect width="100%" height="100%" fill="#2a2a2a"/>
      <g fill="none" stroke="#777" stroke-width="8" stroke-linecap="round" stroke-linejoin="round">
        <rect x="240" y="170" width="160" height="120" rx="12"/>
        <circle cx="285" cy="215" r="14"/>
        <path d="M250 280 l45 -45 l35 35 l25 -25 l35 35"/>
        <path d="M215 145 L425 315"/>
      </g>
      <text x="320" y="360" fill="#aaa" font-family="sans-serif" font-size="24" text-anchor="middle">
        Image not available
      </text>
    </svg>
  `);

export default function Lightbox({ photo, query, onClose, dim, showCorrection = true }) {
  const [failed, setFailed] = useState(false);

  // reset the failed state whenever a different photo is opened
  useEffect(() => {
    setFailed(false);
  }, [photo?.id]);

  useEffect(() => {
    if (!photo) return;
    const onKey = (e) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [photo, onClose]);

  if (!photo) return null;

  const hasImage = Boolean(photo.id) && !failed;

  return (
    <div id="lightbox" onClick={onClose}>
      <div className="lightbox-content" onClick={(e) => e.stopPropagation()}>
        <img
          src={hasImage ? imgUrl(photo.id) : PLACEHOLDER}
          alt={hasImage ? photo.id : "Image not available"}
          onClick={onClose}
          onError={() => setFailed(true)}
        />
        <div className="cap">
          {photo.id ?? "No image ID"} {photo.raw_path}
        </div>
        {/* key resets the form whenever a different photo is opened */}
        {showCorrection && photo.id && (
          <CorrectionForm key={photo.id} photo={photo} query={query} dim={dim} />
        )}
      </div>
    </div>
  );
}