// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { RouterProvider, createBrowserRouter } from "react-router-dom";
import { ROUTER_BASENAME } from "../config/runtimeConfig";
import { routes } from "./routes";

const router = createBrowserRouter(routes, { basename: ROUTER_BASENAME });

export default function App() {
  return <RouterProvider router={router} />;
}
