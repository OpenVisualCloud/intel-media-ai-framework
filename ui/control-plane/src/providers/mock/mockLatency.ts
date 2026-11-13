/** Short artificial latency so pages exercise their loading states. */
const MOCK_LATENCY_MS = 180;

export function respond<T>(data: T): Promise<T> {
  return new Promise((resolve) => {
    setTimeout(() => resolve(structuredClone(data)), MOCK_LATENCY_MS);
  });
}
