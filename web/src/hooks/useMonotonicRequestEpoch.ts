import React from "react";

/// Tracks client-side prediction request epoch so stale HTTP responses arriving
/// out-of-order after rapid typing never overwrite newer editor snapshots.
export function useMonotonicRequestEpoch() {
  const epochRef = React.useRef(0);

  const nextEpoch = React.useCallback(() => {
    epochRef.current += 1;
    return epochRef.current;
  }, []);

  const isCurrent = React.useCallback((epoch: number) => {
    return epoch === epochRef.current;
  }, []);

  return { nextEpoch, isCurrent };
}
