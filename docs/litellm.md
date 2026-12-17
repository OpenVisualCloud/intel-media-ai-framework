# Model and MCP Server Management with LiteLLM

[← Back to Getting Started](getting-started.md#32-user-guides)

> Default username for the LiteLLM app is `admin` at `http://127.0.0.1:4000/ui`, using the `LITELLM_MASTER_KEY` value in
> `enterprise-agent-toolkit/docker/.env`.
>
> Alternatively, you may run the following command to retrieve the value:
>
> ```bash
> grep '^LITELLM_MASTER_KEY=' enterprise-agent-toolkit/docker/.env
> ```

LiteLLM is the model and MCP gateway for the Intel® Media AI Framework. Use its administration interface to review
configuration and register additional custom model or MCP server endpoints.

> **Video Walkthroughs:** We have also provided video walkthroughs to guide you through LiteLLM.
> Download the [LiteLLM Walkthrough here](video-guide.md#5-navigating-litellm).

Open LiteLLM from the Control Plane via **Models & MCP** → **Open LiteLLM**, or navigate to `http://127.0.0.1:4000/ui`.

![Models & MCP Card with Open LiteLLM Link](images/litellm-management-1.png)

Sign in to LiteLLM:

- **Username:** `admin`
- **Password:** *\<Your LiteLLM master key\>*

![LiteLLM Sign-in Window](images/litellm-management-2.png)

After signing in, LiteLLM opens the **Models + Endpoints** page.

![LiteLLM Models + Endpoints Dashboard](images/litellm-management-3.png)

## (Optional) Registering a Custom Model Endpoint

*(Optional: All default models are pre-registered, use this only if you have a custom model to add e.g.,
an Intel® Arc™ Pro B60 or B70 GPU hosted model service).*

Registering a model connects an existing model service to LiteLLM. It does not download the model or start an inference
server. Before proceeding, obtain the model’s endpoint, model identifier, and any required API credentials.

1. Navigate to **Models + Endpoints** and click **Add Model**.
2. Select the provider matching your service (e.g., `vllm`).
3. Enter connection details:
   - **Model name:** Name used by applications requesting this model via LiteLLM.
   - **Provider model identifier:** Identifier expected by the inference server.
   - **API base:** Model service base URL (e.g., `http://127.0.0.1:8001/v1`).
   - **API key:** Credential required by the model service (if applicable).

   ![LiteLLM Add Model Form](images/litellm-register-custom-model-1.png)

4. Save the model and confirm it appears in the list.
5. Open its details and select **Test Connection** to verify access.

   ![LiteLLM Test Connection Button](images/litellm-register-custom-model-2.png)

6. Return to **Models & MCP** in the Control Plane and click **Refresh status** to verify the model appears in the
   catalog.
7. In Langflow, click the refresh button of the Agent's model dropdown: the model appears there, ticked. Untick it in
   Langflow's model settings if it is not a chat model.

> **Note:** The endpoint must be reachable from within the LiteLLM container. In container environments, `localhost`
refers to the container itself. Refer to [Endpoint Connectivity and Proxy
Settings](troubleshooting.md#endpoint-connectivity-and-proxy-settings) for corporate proxy environments.

## (Optional) Registering a Custom MCP Server Endpoint

*(Optional: All default framework MCP servers are registered automatically during setup).*

1. In LiteLLM, select **MCP Servers** → **Add New MCP Server**.

   ![LiteLLM MCP Servers List View](images/litellm-register-custom-mcp-server-1.png)

2. Choose **+ Custom Server**.

   ![Add MCP Server Selection Modal](images/litellm-register-custom-mcp-server-2.png)

3. Enter server details:
   - **Server name:** Unique name identifying the server.
   - **Server URL:** Complete endpoint path (e.g., `http://media-processing:8765/mcp`).
   - **Transport:** Select transport type (default is `Streamable HTTP`).
   - **Authentication:** Select method and specify credentials if needed.

   ![Add New MCP Server Configuration Dialog](images/litellm-register-custom-mcp-server-3.png)

4. Save and verify that the server displays as **Connected**. Inspect enabled tools.

   ![Connection Status and Tool Configuration Checklist](images/litellm-register-custom-mcp-server-4.png)

5. Inspect discovered tools and test them via the tool testing playground.

   ![LiteLLM MCP Tools Testing Playground](images/litellm-register-custom-mcp-server-5.png)

6. Return to the Control Plane, click **Refresh status**, and verify the server appears under **MCP availability**.

[Next: Langflow Pipeline Designer Walkthrough →](langflow.md)
