// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Link } from "react-router-dom";
import { PageHeader } from "../components/PageHeader";
import { SectionCard } from "../components/SectionCard";
import { ROUTES } from "../app/routePaths";

export function NotFoundPage() {
  return (
    <>
      <PageHeader title="Page not found" purpose="The requested Control Plane route does not exist." />
      <SectionCard title="Return to a known area">
        <Link
          to={ROUTES.overview}
          className="inline-flex items-center rounded-md bg-[var(--color-brand)] px-3 py-1.5 text-sm font-medium text-white hover:bg-[var(--color-brand-strong)]"
        >
          Go to Overview
        </Link>
      </SectionCard>
    </>
  );
}
