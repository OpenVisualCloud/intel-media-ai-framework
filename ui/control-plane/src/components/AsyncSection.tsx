// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";
import type { AsyncState } from "../hooks/useAsyncData";
import { ErrorBlock } from "./ErrorBlock";
import { LoadingBlock } from "./LoadingBlock";

interface AsyncSectionProps<T> {
  state: AsyncState<T>;
  loadingRows?: number;
  errorMessage?: string;
  children: (data: T) => ReactNode;
}

/**
 * Applies the loading, error and empty conventions of the blueprint uniformly
 * so no page renders a false "Unavailable" state while data is pending.
 */
export function AsyncSection<T>({ state, loadingRows, errorMessage, children }: AsyncSectionProps<T>) {
  if (state.loading) return <LoadingBlock rows={loadingRows} />;
  if (state.error || state.data === undefined) {
    return <ErrorBlock message={errorMessage ?? state.error} onRetry={state.reload} />;
  }
  return <>{children(state.data)}</>;
}
