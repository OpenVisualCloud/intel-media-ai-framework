# Database Monitoring with pgAdmin

[← Back to Getting Started](getting-started.md#32-user-guides)

> Default username for the pgAdmin app is `admin@example.com` at `http://127.0.0.1:5050`, using the `PGADMIN_PASSWORD`
> value in `ui/pgadmin/.env`.
>
> Alternatively, you may run the following command to retrieve the value:
>
> ```bash
> grep '^PGADMIN_PASSWORD=' ui/pgadmin/.env
> ```

The Intel® Media AI Framework stores indexed media information in PostgreSQL with the `pgvector` extension, supporting
vector search. Use pgAdmin to browse databases, inspect tables, and view stored records.

> **Video Walkthroughs:** We have also provided video walkthroughs to guide you through pgAdmin.
> Download the [pgAdmin Walkthrough here](video-guide.md#8-navigating-pgadmin-and-langflow-traces).

To open pgAdmin, select **Data Services** in the Control Plane, then select **Open pgAdmin**, or navigate directly to
`http://127.0.0.1:5050`.

![Control Plane - Data Services Selected](images/pgadmin-database-monitoring-1.png)

![Data Services Overview and Open pgAdmin Button](images/pgadmin-database-monitoring-2.png)

## Browsing Database Structure

1. In the left browser panel of pgAdmin, expand the preconfigured `agentic-postgres` server.
2. Expand **Databases** → **agentdb**.
3. Expand **Schemas** to explore stored data:
   - `public`: Media search index tables, including `source_asset`, `fusion_chunk`, and `text_observation`.
   - `curation`: Curation job records, stored in the `job` table.

![pgAdmin Dashboard Overview](images/pgadmin-browsing-database-structure-1.png)

![Expanding agentdb Schemas in pgAdmin](images/pgadmin-browsing-database-structure-2.png)

## Viewing Table Data

1. Under the required schema, expand **Tables**.
2. Right-click a table, such as `fusion_chunk`.
3. Select **View/Edit Data** → **First 100 Rows**.
4. Review the records in the data grid.

![pgAdmin View Data Menu Navigation](images/pgadmin-viewing-table-data-1.png)

![pgAdmin Table Rows Output Grid](images/pgadmin-viewing-table-data-2.png)

> **Caution:** The default pgAdmin connection has administrative access. Do not edit or delete records while monitoring
the database. Records appear only after media has been curated and indexed.

[Next: Model and MCP Server Management with LiteLLM →](litellm.md)
