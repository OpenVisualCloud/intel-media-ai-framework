// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";

const WAIT_MESSAGES = [
  "Finishing the upload…",
  "Saving the video on the server…",
  "Still saving, please wait…",
  "Long videos take a minute or more…",
  "Good time to grab a coffee…",
  "Hang tight, still working…",
  "Still working on it…",
  "That's a long video you have there…",
];
const SECONDS_PER_MESSAGE = 8;

/**
 * Upload status text. At 100% the browser has sent the file, but the server still has to receive and save it, which
 * can take a minute or more for a long video; looping messages and a timer show it has not stalled.
 */
export function useUploadLabel(progress: number | null): string {
  const sent = progress !== null && progress >= 1;
  const [waited, setWaited] = useState(0);

  useEffect(() => {
    if (!sent) return;
    const start = Date.now();
    const timer = setInterval(() => setWaited(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => {
      clearInterval(timer);
      setWaited(0);
    };
  }, [sent]);

  if (progress === null) return "";
  if (!sent) return `Uploading… ${Math.round(progress * 100)}%`;
  const message = WAIT_MESSAGES[Math.floor(waited / SECONDS_PER_MESSAGE) % WAIT_MESSAGES.length];
  return `${message} ${waited} s`;
}
