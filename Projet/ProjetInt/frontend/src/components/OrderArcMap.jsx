import { useEffect, useRef, useState } from "react";
import { ArcLayer } from "@deck.gl/layers";
import { MapLibreOverlay } from "@deck.gl/maplibre";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";

const BASEMAP_STYLE =
  "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json";

function midpoint(order) {
  return [
    (order.start_lon + order.dest_lon) / 2,
    (order.start_lat + order.dest_lat) / 2,
  ];
}

export default function OrderArcMap({ order }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const overlayRef = useRef(null);
  const initialOrderRef = useRef(order);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (!containerRef.current) return undefined;
    const initialOrder = initialOrderRef.current;
    let cancelled = false;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: BASEMAP_STYLE,
      center: midpoint(initialOrder),
      zoom: 1,
      attributionControl: { compact: true },
    });
    map.addControl(
      new maplibregl.NavigationControl({ showCompass: false }),
      "top-right",
    );

    map.on("load", () => {
      if (cancelled) return;
      const overlay = new MapLibreOverlay({
        interleaved: false,
        layers: [],
      });
      map.addControl(overlay);
      overlayRef.current = overlay;
      setReady(true);
    });

    mapRef.current = map;

    return () => {
      cancelled = true;
      overlayRef.current = null;
      mapRef.current = null;
      setReady(false);
      map.remove();
    };
  }, []);

  useEffect(() => {
    if (!ready) return;
    const overlay = overlayRef.current;
    const map = mapRef.current;
    if (!overlay || !map || !order) return;

    overlay.setProps({
      layers: [
        new ArcLayer({
          id: "order-arc",
          data: [order],
          getSourcePosition: (item) => [item.start_lon, item.start_lat],
          getTargetPosition: (item) => [item.dest_lon, item.dest_lat],
          getSourceColor: [0, 120, 255, 200],
          getTargetColor: [255, 80, 80, 200],
          getWidth: 2,
          pickable: true,
          autoHighlight: true,
        }),
      ],
      getTooltip: ({ object }) =>
        object ? `${object.destination_country}` : null,
    });

    map.easeTo({
      center: midpoint(order),
      zoom: 1,
      duration: 450,
    });
  }, [order, ready]);

  return (
    <div className="map-wrap">
      <div ref={containerRef} className="map-canvas" />
      <div className="map-legend">
        <span>
          <i className="map-dot source" /> Order coordinates
        </span>
        <span>
          <i className="map-dot target" /> Country center
        </span>
      </div>
    </div>
  );
}
