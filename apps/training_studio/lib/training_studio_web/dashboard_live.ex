defmodule TrainingStudioWeb.DashboardLive do
  use Phoenix.LiveView, layout: false
  alias TrainingStudio.ApiClient

  def mount(_params, %{"operator" => true}, socket) do
    socket = assign(socket, experiments: [], datasets: [], clusters: [], selected: nil,
      status: nil, error: nil, notice: nil, busy: false, confirm: nil, metrics: [], logs: nil, monitor_error: nil, polling: false, checkpoints: nil, accounting: nil, compare_ids: [], comparison: nil, attempts: [], recovery_enabled: false, recovery_step: nil, scientific_snapshot: nil, publication: nil, evidence: [], science_error: nil, science_experiment: nil, remote_task: nil, remote_epoch: 0, budget: nil, budget_error: nil, budget_estimate: nil, hpc_profile: nil, hpc_discovery: nil, hpc_software: nil, hpc_module_details: nil, hpc_module_preview: nil, hpc_transfer_diagnostics: nil, hpc_runtime_inventory: nil, runtime_wheelhouses: nil, source_revisions: nil, runtime_transfers: nil, hpc_preflight: nil, hpc_error: nil, research: nil, dataset_lifecycle: nil, dataset_error: nil, dataset_tasks: nil, dataset_confirm: nil, cpu_options: nil, cpu_tasks: [], cpu_error: nil, connectivity: nil, connectivity_error: nil, connectivity_confirm: false, worker_status: nil, worker_error: nil, worker_confirm: nil, registry_items: [], registry_enabled: false, registry_confirm: nil, registry_error: nil, scan_target: "", scan_attempt: "", scan_result: nil, scan_error: nil)
    {:ok, if(connected?(socket), do: socket |> refresh() |> load_connectivity(), else: socket)}
  end
  def mount(_, _, socket), do: {:ok, redirect(socket, to: "/")}

  defp refresh(socket) do
    Enum.reduce([experiments: "/experiments", datasets: "/datasets", clusters: "/clusters"],
      assign(socket, :error, nil), fn {key, path}, acc ->
        case ApiClient.request(:get, path) do
          {:ok, rows} when is_list(rows) -> assign(acc, key, rows)
          {:error, error} -> assign(acc, :error, error)
          _ -> assign(acc, :error, "Respuesta inesperada")
        end
      end)
  end

  defp change_connectivity(socket, enabled) do
    socket = socket |> invalidate_remote() |> assign(connectivity_confirm: false, polling: false, hpc_preflight: nil, hpc_discovery: nil, hpc_software: nil, hpc_module_details: nil, hpc_module_preview: nil, hpc_transfer_diagnostics: nil, hpc_runtime_inventory: nil, status: nil)
    case ApiClient.request(:post, "/connectivity", %{remote_enabled: enabled}) do
      {:ok, %{"remote_enabled" => ^enabled} = result} ->
        assign(socket, connectivity: result, connectivity_error: nil)
      _ -> assign(socket, connectivity: nil, connectivity_error: "Cambio no confirmado; consulta la política antes de repetir")
    end
  end

  defp load_connectivity(socket) do
    case ApiClient.request(:get, "/connectivity") do
      {:ok, %{"remote_enabled" => enabled} = result} when is_boolean(enabled) ->
        assign(socket, connectivity: result, connectivity_error: nil)
      _ -> assign(socket, connectivity: nil, connectivity_error: "No se pudo consultar la política de conexión")
    end
  end

  defp refresh_selected(socket) do
    case socket.assigns.selected do
      %{"id" => id} ->
        case ApiClient.request(:get, "/experiments/#{id}") do
          {:ok, exp} -> assign(socket, selected: exp, confirm: nil)
          {:error, e} -> assign(socket, selected: nil, confirm: nil, polling: false, error: e)
        end
      _ -> socket
    end
  end

  defp load_attempts(socket) do
    id = (socket.assigns.selected || %{})["id"]
    socket = if id != socket.assigns.science_experiment, do: invalidate_remote(socket), else: socket
    socket = if id != socket.assigns.science_experiment, do: assign(socket, scientific_snapshot: nil, publication: nil, evidence: [], science_error: nil, science_experiment: id), else: socket
    socket = assign(socket, attempts: [], recovery_enabled: false, recovery_step: nil, confirm: nil,
      scan_attempt: "", scan_result: nil, scan_error: nil)
    case socket.assigns.selected do
      %{"id" => id} ->
        case ApiClient.request(:get, "/experiments/#{id}/attempts") do
          {:ok, %{"attempts" => rows, "remote_resume_enabled" => enabled}} ->
            assign(socket, attempts: rows, recovery_enabled: enabled == true)
          {:error, e} -> assign(socket, :error, e)
          _ -> socket
        end
      _ -> socket
    end
  end

  defp can_recover?(assigns) do
    assigns.recovery_enabled and
      match?([%{"number" => 1, "state" => state}] when state in ["FAILED","TIMEOUT","CANCELLED","PREEMPTED"], assigns.attempts)
  end

  defp recovery_pending?(assigns) do
    match?(%{"number" => 2, "state" => "SUBMITTING", "job_id" => nil}, List.last(assigns.attempts))
  end

  defp clear_monitor(socket), do: socket |> invalidate_remote() |> assign(status: nil, metrics: [], logs: nil,
    checkpoints: nil, accounting: nil, polling: false, monitor_error: nil)

  # Keep the physical request slot occupied until completion, even when its
  # result has become stale. Cancelling an HTTP client cannot cancel SSH on
  # the API server.
  defp invalidate_remote(socket), do: assign(socket, remote_epoch: socket.assigns.remote_epoch + 1)

  defp start_remote(socket, kind, method, path, body \\ nil) do
    if socket.assigns.remote_task do
      socket
    else
      epoch = socket.assigns.remote_epoch
      name = {:remote, make_ref()}
      socket
      |> assign(remote_task: %{name: name, epoch: epoch, kind: kind})
      |> start_async(name, fn -> ApiClient.request(method, path, body) end)
    end
  end

  def handle_async({:remote, _} = name, result, socket) do
    case socket.assigns.remote_task do
      %{name: ^name, epoch: epoch, kind: kind} ->
        socket = assign(socket, remote_task: nil)
        socket = if epoch == socket.assigns.remote_epoch do
          apply_remote(socket, kind, result)
        else
          socket
        end
        {:noreply, socket}
      _ -> {:noreply, socket}
    end
  end

  defp apply_remote(socket, :registry_publish, {:ok, {:ok, %{"state" => "PUBLISHED"}}}), do: assign(socket, notice: "Publicación verificada; actualiza la cola", registry_error: nil)
  defp apply_remote(socket, :registry_publish, _), do: assign(socket, registry_error: "Publicación no confirmada; actualiza la cola antes de repetir")
  defp apply_remote(socket, :reconcile_accounting, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, accounting: result, monitor_error: nil)
  defp apply_remote(socket, :hpc_discovery, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_discovery: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_discovery, _), do: assign(socket, hpc_discovery: nil, hpc_error: "Descubrimiento no disponible")
  defp apply_remote(socket, :hpc_software, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_software: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_software, _), do: assign(socket, hpc_software: nil, hpc_error: "Inventario de software no disponible")
  defp apply_remote(socket, :hpc_module_details, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_module_details: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_module_details, _), do: assign(socket, hpc_module_details: nil, hpc_error: "Metadatos de módulo no disponibles")
  defp apply_remote(socket, :hpc_module_preview, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_module_preview: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_module_preview, _), do: assign(socket, hpc_module_preview: nil, hpc_error: "Vista previa no disponible")
  defp apply_remote(socket, :hpc_transfer_diagnostics, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_transfer_diagnostics: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_transfer_diagnostics, _), do: assign(socket, hpc_transfer_diagnostics: nil, hpc_error: "Diagnóstico de transferencia no disponible")
  defp apply_remote(socket, :hpc_runtime_inventory, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_runtime_inventory: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_runtime_inventory, _), do: assign(socket, hpc_runtime_inventory: nil, hpc_error: "Inventario del runtime no disponible")
  defp apply_remote(socket, :hpc_preflight, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, hpc_preflight: result, hpc_error: nil)
  defp apply_remote(socket, :hpc_preflight, _), do: assign(socket, hpc_preflight: nil, hpc_error: "Diagnóstico no disponible")
  defp apply_remote(socket, :research, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, research: result, error: nil)
  defp apply_remote(socket, :research, _), do: assign(socket, research: nil, error: "Comparación científica no disponible")
  defp apply_remote(socket, :metrics, {:ok, {:ok, %{"points" => points}}}) when is_list(points),
    do: assign(socket, metrics: points, monitor_error: nil)
  defp apply_remote(socket, :logs, {:ok, {:ok, %{"text" => text}}}) when is_binary(text),
    do: assign(socket, logs: text, monitor_error: nil)
  defp apply_remote(socket, {:inspect, key, kind}, {:ok, {:ok, result}}) when is_map(result),
    do: assign(socket, [{key, result[kind]}, {:monitor_error, nil}])
  defp apply_remote(socket, :preview, {:ok, {:ok, %{"manifest" => manifest, "sha256" => sha} = snapshot}})
      when is_map(manifest) and is_binary(sha),
    do: assign(socket, scientific_snapshot: snapshot, publication: nil, science_error: nil)
  defp apply_remote(socket, :ingest, {:ok, {:ok, %{"evidence" => nil}}}),
    do: assign(socket, science_error: "Sin evidencia en la ventana remota")
  defp apply_remote(socket, :ingest, {:ok, {:ok, %{"evidence" => _}}}) do
    id = socket.assigns.selected["id"]
    start_remote(socket, :evidence, :get, "/experiments/#{id}/runtime-evidence")
  end
  defp apply_remote(socket, :evidence, {:ok, {:ok, %{"observations" => rows}}}) when is_list(rows),
    do: assign(socket, evidence: rows, science_error: nil)
  defp apply_remote(socket, kind, result) do
    error = case result do
      {:ok, {:error, e}} -> e
      _ -> "Consulta interrumpida o respuesta inesperada"
    end
    if kind in [:preview, :ingest, :evidence] do
      assign(socket, science_error: error)
    else
      assign(socket, monitor_error: error, polling: false)
    end
  end

  def handle_event("reconcile_accounting", %{"number" => raw}, %{assigns: %{selected: %{"id" => id}}} = socket) do
    case Integer.parse(raw) do
      {number, ""} ->
        if Enum.any?(socket.assigns.attempts, &(&1["number"] == number and is_binary(&1["job_id"]))) do
          {:noreply, start_remote(socket, :reconcile_accounting, :post, "/experiments/#{id}/attempts/#{number}/reconcile-accounting")}
        else
          {:noreply, socket}
        end
      _ -> {:noreply, socket}
    end
  end
  def handle_event("scan_profile_edit", %{"target_json" => text, "attempt_number" => number}, socket)
      when is_binary(text) and byte_size(text) <= 16_384 and is_binary(number) and byte_size(number) <= 10 do
    {:noreply, assign(socket, scan_target: text, scan_attempt: number, scan_result: nil, scan_error: nil)}
  end
  def handle_event("scan_profile_edit", _, socket),
    do: {:noreply, assign(socket, scan_result: nil, scan_error: "Objetivo demasiado grande o inválido")}

  def handle_event("scan_profile_lookup", %{"target_json" => text, "attempt_number" => number}, socket)
      when is_binary(text) and byte_size(text) > 0 and byte_size(text) <= 16_384 and is_binary(number) and byte_size(number) <= 10 do
    socket = assign(socket, scan_target: text, scan_attempt: number, scan_result: nil, scan_error: nil)
    case scan_binding(socket, number) do
      {:ok, binding} ->
        case ApiClient.request(:post, "/research/scan-profiles/recommend", %{target_json: text, attempt: binding}) do
          {:ok, %{"experimental" => true, "runtime_verified" => false, "runtime_modified" => false,
                  "submission_authorized" => false, "target" => target, "compatibility" => compatibility,
                  "attempt" => returned} = result}
              when is_map(target) and is_map(compatibility) and returned == binding ->
            {:noreply, assign(socket, scan_result: result)}
          {:error, e} -> {:noreply, assign(socket, scan_error: e)}
          _ -> {:noreply, assign(socket, scan_error: "Respuesta de perfil no verificable")}
        end
      :error -> {:noreply, assign(socket, scan_error: "Selecciona un intento con recibo confirmado")}
    end
  end
  def handle_event("scan_profile_lookup", _, socket),
    do: {:noreply, assign(socket, scan_result: nil, scan_error: "Introduce un objetivo JSON válido (máx. 16 KiB)")}

  def handle_event("hpc_profile", _, socket) do
    case ApiClient.request(:get, "/hpc/profile") do
      {:ok, result} -> {:noreply, assign(socket, hpc_profile: result, hpc_error: nil)}
      {:error, e} -> {:noreply, assign(socket, hpc_profile: nil, hpc_error: e)}
    end
  end
  def handle_event("hpc_discovery", _, socket) do
    if socket.assigns.remote_task do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(hpc_discovery: nil, hpc_error: nil)
        |> start_remote(:hpc_discovery, :post, "/hpc/discovery")}
    end
  end
  def handle_event("hpc_software", _, socket) do
    if socket.assigns.remote_task || !(socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"]) do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(hpc_software: nil, hpc_module_details: nil, hpc_module_preview: nil, hpc_error: nil)
        |> start_remote(:hpc_software, :post, "/hpc/software")}
    end
  end
  def handle_event("hpc_module_details", %{"module" => name}, socket) do
    versions = ((socket.assigns.hpc_software || %{})["modules"] || %{}) |> Map.values() |> List.flatten()
    if socket.assigns.remote_task || !(socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"]) || name not in versions do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(hpc_module_details: nil, hpc_error: nil)
        |> start_remote(:hpc_module_details, :post, "/hpc/module-details", %{module: name})}
    end
  end
  def handle_event("hpc_module_details", _, socket), do: {:noreply, socket}
  def handle_event("hpc_module_preview", params, socket) do
    names = params["modules"] || []
    versions = ((socket.assigns.hpc_software || %{})["modules"] || %{}) |> Map.values() |> List.flatten()
    cond do
      socket.assigns.remote_task || !(socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"]) ->
        {:noreply, socket}
      !is_list(names) || length(names) not in 1..8 || Enum.uniq(names) != names || !Enum.all?(names, &(&1 in versions)) ->
        {:noreply, assign(socket, hpc_module_preview: nil, hpc_error: "Selecciona entre uno y ocho módulos distintos")}
      true ->
        {:noreply, socket |> assign(hpc_module_preview: nil, hpc_error: nil)
          |> start_remote(:hpc_module_preview, :post, "/hpc/module-preview", %{modules: names})}
    end
  end
  def handle_event("hpc_transfer_diagnostics", _, socket) do
    if socket.assigns.remote_task || !(socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"]) do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(hpc_transfer_diagnostics: nil, hpc_error: nil)
        |> start_remote(:hpc_transfer_diagnostics, :post, "/hpc/transfer-diagnostics")}
    end
  end
  def handle_event("runtime_wheelhouses", _, socket) do
    case ApiClient.request(:get, "/runtime/wheelhouses") do
      {:ok, result} -> {:noreply, assign(socket, runtime_wheelhouses: result, hpc_error: nil)}
      {:error, e} -> {:noreply, assign(socket, runtime_wheelhouses: nil, hpc_error: e)}
    end
  end
  def handle_event("source_revisions", _, socket) do
    case ApiClient.request(:get, "/source/revisions") do
      {:ok, result} -> {:noreply, assign(socket, source_revisions: result, hpc_error: nil)}
      {:error, e} -> {:noreply, assign(socket, source_revisions: nil, hpc_error: e)}
    end
  end
  def handle_event("runtime_transfers", _, socket) do
    case ApiClient.request(:get, "/runtime/transfers") do
      {:ok, result} -> {:noreply, assign(socket, runtime_transfers: result, hpc_error: nil)}
      {:error, e} -> {:noreply, assign(socket, runtime_transfers: nil, hpc_error: e)}
    end
  end
  def handle_event("runtime_stage", %{"input_id" => id, "confirmed" => "yes", "quota_reviewed" => "yes"}, socket) do
    rows = ((socket.assigns.runtime_wheelhouses || %{})["wheelhouses"] || []) ++ ((socket.assigns.source_revisions || %{})["sources"] || [])
    if Enum.any?(rows, &(&1["id"] == id)) && socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"] do
      case ApiClient.request(:post, "/runtime/transfers", %{input_id: id, confirmed: true, quota_reviewed: true}) do
        {:ok, _} -> {:noreply, assign(socket, runtime_transfers: nil, notice: "Transferencia en cola; actualiza su estado", hpc_error: nil)}
        {:error, e} -> {:noreply, assign(socket, hpc_error: e)}
      end
    else
      {:noreply, socket}
    end
  end
  def handle_event("runtime_stage", _, socket), do: {:noreply, assign(socket, hpc_error: "Confirma transferencia y revisión de cuota")}
  def handle_event("runtime_verify", %{"task_id" => id, "remote_stopped" => "yes"}, socket) do
    tasks = (socket.assigns.runtime_transfers || %{})["tasks"] || []
    if Enum.any?(tasks, &(to_string(&1["id"]) == id && &1["state"] in ["RUNNING", "UNCERTAIN"])) && socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"] do
      case ApiClient.request(:post, "/runtime/transfers/#{id}/verify", %{remote_stopped: true}) do
        {:ok, _} -> {:noreply, assign(socket, runtime_transfers: nil, notice: "Verificación en cola sin reenvío", hpc_error: nil)}
        {:error, e} -> {:noreply, assign(socket, hpc_error: e)}
      end
    else
      {:noreply, socket}
    end
  end
  def handle_event("runtime_verify", _, socket), do: {:noreply, assign(socket, hpc_error: "Confirma que el proceso remoto anterior terminó")}
  def handle_event("hpc_runtime_inventory", _, socket) do
    if socket.assigns.remote_task || !(socket.assigns.connectivity && socket.assigns.connectivity["remote_enabled"]) do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(hpc_runtime_inventory: nil, hpc_error: nil)
        |> start_remote(:hpc_runtime_inventory, :post, "/hpc/runtime-inventory")}
    end
  end
  def handle_event("hpc_preflight", _, socket) do
    if socket.assigns.remote_task do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(hpc_preflight: nil, hpc_error: nil)
        |> start_remote(:hpc_preflight, :post, "/hpc/preflight")}
    end
  end
  def handle_event("connectivity_refresh", _, socket) do
    {:noreply, load_connectivity(socket)}
  end
  def handle_event("connectivity_ask", _, socket) do
    {:noreply, assign(socket, connectivity_confirm: true)}
  end
  def handle_event("connectivity_dismiss", _, socket) do
    {:noreply, assign(socket, connectivity_confirm: false)}
  end
  def handle_event("connectivity_enable", _, %{assigns: %{connectivity_confirm: true}} = socket) do
    {:noreply, change_connectivity(socket, true)}
  end
  def handle_event("connectivity_enable", _, socket), do: {:noreply, socket}
  def handle_event("connectivity_disable", _, socket) do
    {:noreply, change_connectivity(socket, false)}
  end
  def handle_event("worker_ask", %{"id" => raw, "action" => action}, socket) when action in ["reconcile","resume"] do
    rows = get_in(socket.assigns.worker_status || %{}, ["queues","dataset","unresolved"]) || []
    case Integer.parse(raw) do
      {id, ""} ->
        if Enum.any?(rows, &(&1["id"] == id)), do: {:noreply, assign(socket, worker_confirm: {id,action})}, else: {:noreply,socket}
      _ -> {:noreply,socket}
    end
  end
  def handle_event("cpu_reconcile_ask", %{"id" => raw}, socket) do
    rows = get_in(socket.assigns.worker_status || %{}, ["queues","cpu","unresolved"]) || []
    case Integer.parse(raw) do
      {id, ""} ->
        if Enum.any?(rows, &(&1["id"] == id)), do: {:noreply, assign(socket, worker_confirm: {id,"cpu-reconcile"})}, else: {:noreply,socket}
      _ -> {:noreply,socket}
    end
  end
  def handle_event("worker_dismiss", _, socket), do: {:noreply, assign(socket, worker_confirm: nil)}
  def handle_event("worker_confirm", _, %{assigns: %{worker_confirm: {id,action}}} = socket) do
    body = if action == "resume", do: %{remote_stopped: true}, else: %{confirmed: true}
    socket = assign(socket, worker_confirm: nil)
    path = if action == "cpu-reconcile", do: "/workers/cpu/#{id}/reconcile", else: "/workers/dataset/#{id}/#{action}"
    case ApiClient.request(:post, path, body) do
      {:ok, _} -> {:noreply, assign(socket, worker_status: nil, worker_error: nil, notice: "Operación aceptada; actualiza el estado de colas")}
      {:error, e} -> {:noreply, assign(socket, worker_error: e)}
    end
  end
  def handle_event("worker_confirm", _, socket), do: {:noreply,socket}
  def handle_event("registry_list", _, socket) do
    case ApiClient.request(:get, "/registry/publications") do
      {:ok, %{"items" => items,"enabled" => enabled}} -> {:noreply, assign(socket, registry_items: items, registry_enabled: enabled, registry_error: nil)}
      _ -> {:noreply, assign(socket, registry_error: "Cola científica no disponible")}
    end
  end
  def handle_event("registry_ask", %{"digest" => digest,"action" => action}, socket) when action in ["publish","reconcile"] do
    if Enum.any?(socket.assigns.registry_items, &(&1["sha256"] == digest and &1["state"] == (if action == "publish", do: "PENDING", else: "PUBLISHING"))) do
      {:noreply, assign(socket, registry_confirm: {digest,action})}
    else
      {:noreply,socket}
    end
  end
  def handle_event("registry_dismiss", _, socket), do: {:noreply, assign(socket, registry_confirm: nil)}
  def handle_event("registry_confirm", _, %{assigns: %{registry_confirm: {digest,action}}} = socket) do
    socket=assign(socket, registry_confirm: nil, registry_items: [])
    {:noreply, start_remote(socket,:registry_publish,:post,"/registry/publications/#{digest}/#{action}",%{confirmed: true})}
  end
  def handle_event("registry_confirm", _, socket), do: {:noreply,socket}
  def handle_event("worker_status", _, socket) do
    case ApiClient.request(:get, "/workers/status") do
      {:ok, result} -> {:noreply, assign(socket, worker_status: result, worker_error: nil)}
      {:error, e} -> {:noreply, assign(socket, worker_status: nil, worker_error: e)}
    end
  end
  def handle_event("cpu_options", _, socket) do
    case ApiClient.request(:get, "/cpu/options") do
      {:ok, result} -> {:noreply, assign(socket, cpu_options: result, cpu_error: nil)}
      {:error, e} -> {:noreply, assign(socket, cpu_error: e)}
    end
  end
  def handle_event("cpu_tasks", _, socket) do
    case ApiClient.request(:get, "/cpu/tasks") do
      {:ok, %{"tasks" => rows}} -> {:noreply, assign(socket, cpu_tasks: rows, cpu_error: nil)}
      {:error, e} -> {:noreply, assign(socket, cpu_error: e)}
      _ -> {:noreply, assign(socket, cpu_error: "Respuesta inesperada")}
    end
  end
  def handle_event("cpu_prepare", %{"cpu" => params}, socket) do
    case Integer.parse(params["shard_tokens"] || "") do
      {size, ""} ->
        body = %{documents: params["documents"] || [], model: params["model"], shard_tokens: size}
        case ApiClient.request(:post, "/cpu/tasks", body) do
          {:ok, _} -> {:noreply, assign(socket, cpu_error: nil, notice: "Preparación CPU en cola")}
          {:error, e} -> {:noreply, assign(socket, cpu_error: e)}
        end
      _ -> {:noreply, assign(socket, cpu_error: "Tamaño de shard inválido")}
    end
  end
  def handle_event("dataset_tasks", _, socket) do
    case ApiClient.request(:get, "/dataset-tasks") do
      {:ok, result} -> {:noreply, assign(socket, dataset_tasks: result, dataset_error: nil)}
      {:error, e} -> {:noreply, assign(socket, dataset_error: e)}
    end
  end
  def handle_event("ask_dataset_task", %{"digest" => digest, "action" => action}, socket) do
    rows = (socket.assigns.dataset_lifecycle || %{})["datasets"] || []
    allowed = Enum.any?(rows, fn d ->
      d["digest"] == digest and d["owner"] == "local" and
      ((action == "stage" and d["state"] == "LOCAL") or (action == "handoff" and d["state"] == "REMOTE_VERIFIED"))
    end)
    {:noreply, assign(socket, dataset_confirm: if(allowed, do: {digest, action}, else: nil))}
  end
  def handle_event("dismiss_dataset_task", _, socket), do: {:noreply, assign(socket, dataset_confirm: nil)}
  def handle_event("confirm_dataset_task", _, %{assigns: %{dataset_confirm: {digest, action}}} = socket) do
    socket = assign(socket, dataset_confirm: nil)
    case ApiClient.request(:post, "/dataset-tasks/#{digest}/#{action}") do
      {:ok, _} -> {:noreply, assign(socket, dataset_error: nil, notice: "Operación en cola; requiere worker local")}
      {:error, e} -> {:noreply, assign(socket, dataset_error: e)}
    end
  end
  def handle_event("confirm_dataset_task", _, socket), do: {:noreply, socket}
  def handle_event("dataset_lifecycle", _, socket) do
    case ApiClient.request(:get, "/dataset-lifecycle") do
      {:ok, result} -> {:noreply, assign(socket, dataset_lifecycle: result, dataset_error: nil)}
      {:error, e} -> {:noreply, assign(socket, dataset_lifecycle: nil, dataset_error: e)}
    end
  end
  def handle_event("budget", _, socket) do
    case ApiClient.request(:get, "/budget") do
      {:ok, result} -> {:noreply, assign(socket, budget: result, budget_error: nil)}
      {:error, e} -> {:noreply, assign(socket, budget: nil, budget_error: e)}
    end
  end
  def handle_event("budget_estimate", %{"allocation" => %{"nodes" => n, "minutes" => m}}, socket) do
    with {nodes, ""} when nodes > 0 <- Integer.parse(n),
         {minutes, ""} when minutes > 0 <- Integer.parse(m) do
      case ApiClient.request(:get, "/budget/estimate?nodes=#{nodes}&minutes=#{minutes}") do
        {:ok, result} -> {:noreply, assign(socket, budget_estimate: result, budget_error: nil)}
        {:error, e} -> {:noreply, assign(socket, budget_estimate: nil, budget_error: e)}
      end
    else
      _ -> {:noreply, assign(socket, budget_estimate: nil, budget_error: "Asignación inválida")}
    end
  end

  def handle_event("refresh", _, socket), do: {:noreply, socket |> refresh() |> refresh_selected() |> load_attempts()}
  def handle_event("attempts", _, socket), do: {:noreply, load_attempts(socket)}
  def handle_event("ask_recover", %{"step" => raw}, socket) do
    case Integer.parse(raw) do
      {step, ""} when step > 0 ->
        if can_recover?(socket.assigns) and Enum.any?(socket.assigns.checkpoints || [], &(&1["step"] == step and &1["metadata_present"] == true)) do
          {:noreply, assign(socket, confirm: "recover", recovery_step: step)}
        else
          {:noreply, assign(socket, :error, "Recuperación no disponible")}
        end
      _ -> {:noreply, socket}
    end
  end
  def handle_event("confirm", _, %{assigns: %{selected: %{"id" => id}, confirm: "recover", recovery_step: step}} = socket) when is_integer(step) do
    if can_recover?(socket.assigns) do
      result = ApiClient.request(:post, "/experiments/#{id}/recover", %{"checkpoint_step" => step})
      socket = socket |> clear_monitor() |> load_attempts()
      case result do
        {:ok, _} -> {:noreply, assign(socket, notice: "Recuperación enviada; consultar SLURM", error: nil)}
        {:error, e} -> {:noreply, assign(socket, error: e, notice: nil)}
      end
    else
      {:noreply, assign(socket, confirm: nil, recovery_step: nil)}
    end
  end
  def handle_event("reconcile_recovery", _, %{assigns: %{selected: %{"id" => id}}} = socket) do
    if recovery_pending?(socket.assigns) do
      result = ApiClient.request(:post, "/experiments/#{id}/recover/reconcile")
      socket = socket |> clear_monitor() |> load_attempts()
      case result do
        {:ok, _} -> {:noreply, assign(socket, notice: "Recibo reconciliado", error: nil)}
        {:error, e} -> {:noreply, assign(socket, error: e, notice: nil)}
      end
    else
      {:noreply, socket}
    end
  end
  def handle_event("create", %{"experiment" => params}, socket) do
    try do
      body = Map.take(params, ["dataset_id", "preset", "precision"])
      body = Enum.reduce(~w(seq_len batch_per_device accumulation max_steps save_every nodes minutes seed),
        body, fn k, acc -> Map.put(acc, k, String.to_integer(Map.fetch!(params, k))) end)
      body = Map.put(body, "learning_rate", String.to_float(Map.fetch!(params, "learning_rate")))
      case ApiClient.request(:post, "/experiments", body) do
        {:ok, exp} -> {:noreply, refresh(assign(socket, selected: exp, status: nil, metrics: [], logs: nil, polling: false, checkpoints: nil, accounting: nil, confirm: nil, notice: "Borrador creado")) |> load_attempts()}
        {:error, e} -> {:noreply, assign(socket, :error, e)}
      end
    rescue
      _ -> {:noreply, assign(socket, :error, "Parámetros numéricos inválidos")}
    end
  end
  def handle_event("select", %{"id" => id}, socket) do
    case Enum.find(socket.assigns.experiments, &(&1["id"] == id)) do
      nil -> {:noreply, socket}
      exp -> {:noreply, assign(socket, selected: exp, status: nil, confirm: nil, metrics: [], logs: nil, polling: false, monitor_error: nil, checkpoints: nil, accounting: nil) |> load_attempts()}
    end
  end
  def handle_event("ask", %{"action" => action}, socket) when action in ["submit", "cancel"] do
    {:noreply, assign(socket, :confirm, action)}
  end
  def handle_event("dismiss", _, socket), do: {:noreply, assign(socket, :confirm, nil)}
  def handle_event("confirm", _, %{assigns: %{selected: %{"id" => id}, confirm: action}} = socket)
      when action in ["submit", "cancel"] do
    socket = socket |> invalidate_remote() |> assign(confirm: nil, error: nil, notice: nil)
    case ApiClient.request(:post, "/experiments/#{id}/#{action}") do
      {:ok, _} ->
        socket = refresh(socket)
        exp = Enum.find(socket.assigns.experiments, &(&1["id"] == id)) || socket.assigns.selected
        {:noreply, assign(socket, selected: exp, notice: "Solicitud aceptada; consultar estado SLURM") |> load_attempts()}
      {:error, e} -> {:noreply, assign(socket |> refresh() |> refresh_selected(), :error, e)}
    end
  end
  def handle_event("status", _, %{assigns: %{selected: %{"id" => id}}} = socket) do
    case ApiClient.request(:get, "/experiments/#{id}/status") do
      {:ok, status} -> {:noreply, assign(socket, status: status, error: nil) |> load_attempts()}
      {:error, e} -> {:noreply, assign(socket, :error, e)}
    end
  end
  def handle_event("monitor", _, socket), do: {:noreply, monitor(socket)}
  def handle_event("polling", _, socket) do
    if socket.assigns.polling do
      {:noreply, assign(socket, :polling, false)}
    else
      generation = make_ref()
      Process.send_after(self(), {:monitor_tick, generation}, 15_000)
      {:noreply, assign(socket, polling: true, poll_generation: generation)}
    end
  end
  def handle_event("logs", %{"stream" => stream}, %{assigns: %{selected: %{"id" => id, "job_id" => job}}} = socket)
      when stream in ["out", "err"] and is_binary(job) do
    {:noreply, start_remote(socket, :logs, :get, "/experiments/#{id}/logs?stream=#{stream}")}
  end
  def handle_event("inspect", %{"kind" => kind}, %{assigns: %{selected: %{"id" => id, "job_id" => job}}} = socket)
      when kind in ["checkpoints", "accounting"] and is_binary(job) do
    key = if kind == "checkpoints", do: :checkpoints, else: :accounting
    {:noreply, start_remote(socket, {:inspect, key, kind}, :get, "/experiments/#{id}/#{kind}")}
  end
  def handle_event("compare_toggle", %{"id" => id}, socket) do
    allowed = Enum.any?(socket.assigns.experiments, &(&1["id"] == id and is_binary(&1["job_id"])))
    ids = socket.assigns.compare_ids
    ids = cond do
      id in ids -> List.delete(ids, id)
      allowed and length(ids) < 4 -> ids ++ [id]
      true -> ids
    end
    {:noreply, assign(invalidate_remote(socket), compare_ids: ids, comparison: nil, research: nil)}
  end
  def handle_event("research", _, socket) do
    ids = socket.assigns.compare_ids
    if length(ids) in 2..4 do
      query = Enum.map_join(ids, "&", &("ids=" <> URI.encode_www_form(&1)))
      {:noreply, start_remote(socket, :research, :get, "/research/comparison?" <> query)}
    else
      {:noreply, socket}
    end
  end
  def handle_event("compare", _, socket) do
    ids = socket.assigns.compare_ids
    if length(ids) in 2..4 do
      query = Enum.map_join(ids, "&", &("ids=" <> URI.encode_www_form(&1)))
      case ApiClient.request(:get, "/comparison?" <> query) do
        {:ok, result} -> {:noreply, assign(socket, :comparison, result)}
        {:error, e} -> {:noreply, assign(socket, :error, e)}
      end
    else
      {:noreply, socket}
    end
  end
  def handle_event("science_evidence", _, %{assigns: %{selected: %{"id" => id}}} = socket) do
    {:noreply, start_remote(socket, :evidence, :get, "/experiments/#{id}/runtime-evidence")}
  end

  def handle_event("science_ingest", %{"number" => raw}, %{assigns: %{selected: %{"id" => id}}} = socket) do
    case Integer.parse(raw) do
      {number, ""} ->
        if Enum.any?(socket.assigns.attempts, &(&1["number"] == number and is_binary(&1["job_id"]))) do
          {:noreply, start_remote(socket, :ingest, :post, "/experiments/#{id}/attempts/#{number}/runtime-evidence")}
        else
          {:noreply, socket}
        end
      _ -> {:noreply, socket}
    end
  end

  def handle_event("science_preview", _, %{assigns: %{selected: %{"id" => id}}} = socket) do
    if socket.assigns.remote_task do
      {:noreply, socket}
    else
      {:noreply, socket |> assign(scientific_snapshot: nil, publication: nil, science_error: nil)
        |> start_remote(:preview, :get, "/experiments/#{id}/registry-export-v2")}
    end
  end

  def handle_event("science_queue", _, %{assigns: %{remote_task: nil, selected: %{"id" => id}, scientific_snapshot: %{"sha256" => sha}}} = socket) do
    case ApiClient.request(:post, "/experiments/#{id}/registry-queue-reviewed", socket.assigns.scientific_snapshot) do
      {:ok, %{"sha256" => ^sha, "publication" => publication}} ->
        {:noreply, assign(socket, publication: publication, science_error: nil)}
      {:error, e} -> {:noreply, assign(socket, science_error: e)}
      _ -> {:noreply, assign(socket, science_error: "Recibo de cola inesperado")}
    end
  end
  def handle_event(_, _, socket), do: {:noreply, socket}

  def handle_info({:monitor_tick, generation}, socket) do
    if socket.assigns.polling and socket.assigns[:poll_generation] == generation do
      socket = monitor(socket)
      if socket.assigns.polling, do: Process.send_after(self(), {:monitor_tick, generation}, 15_000)
      {:noreply, socket}
    else
      {:noreply, socket}
    end
  end

  defp monitor(%{assigns: %{selected: %{"id" => id, "job_id" => job}}} = socket) when is_binary(job) do
    start_remote(socket, :metrics, :get, "/experiments/#{id}/metrics")
  end
  defp monitor(socket), do: assign(socket, polling: false)

  defp loss_polyline(points) do
    values = Enum.map(points, & &1["loss"])
    low = Enum.min(values, fn -> 0 end)
    high = Enum.max(values, fn -> 1 end)
    span = max(high - low, 0.000001)
    first = List.first(points)["step"]
    last = List.last(points)["step"]
    Enum.map_join(points, " ", fn p ->
      "#{10 + 580 * (p["step"] - first) / max(last - first, 1)},#{190 - 180 * (p["loss"] - low) / span}"
    end)
  end

  defp scan_binding(_socket, ""), do: {:ok, nil}
  defp scan_binding(%{assigns: %{selected: %{"id" => id}, attempts: attempts}}, value) do
    case Integer.parse(value) do
      {number, ""} when number > 0 ->
        if Enum.any?(attempts, &(&1["number"] == number and is_binary(&1["job_id"]) and &1["job_id"] != "")),
          do: {:ok, %{"experiment_id" => id, "number" => number}}, else: :error
      _ -> :error
    end
  end
  defp scan_binding(_, _), do: :error

  defp scan_reason("insufficient_seeds"), do: "Evidencia insuficiente: hacen falta tres semillas distintas"
  defp scan_reason("consistent_improvement"), do: "Mejora consistente en todas las semillas"
  defp scan_reason("no_consistent_improvement"), do: "Sin mejora consistente; XLA secuencial"
  defp scan_reason("no_confirmed_attempt"), do: "Sin recibo confirmado del intento"
  defp scan_reason("no_runtime_observation"), do: "Sin observación local del runtime"
  defp scan_reason("topology_mismatch"), do: "Topología incompatible con el objetivo experimental"
  defp scan_reason("accelerator_mismatch"), do: "Acelerador incompatible"
  defp scan_reason("source_mismatch"), do: "Revisión Git incompatible o no limpia"
  defp scan_reason("compiler_mismatch"), do: "Versiones JAX/jaxlib incompatibles"
  defp scan_reason("workload_mismatch"), do: "Batch, contexto o precisión incompatibles"
  defp scan_reason("exact_runtime_and_scan_shape_not_observed"), do: "Runtime exacto, orden de dispositivos y dimensiones internas del scan no observados"
  defp scan_reason(_), do: "Identidad no verificada"
  defp scan_ms(value) when is_number(value), do: :erlang.float_to_binary(value * 1000.0, decimals: 4)
  defp scan_ms(_), do: "N/D"
  defp scan_ratio(value) when is_number(value), do: :erlang.float_to_binary(value * 100.0, decimals: 1) <> "%"
  defp scan_ratio(_), do: "N/D"
  defp scan_factor(value) when is_number(value), do: :erlang.float_to_binary(value * 1.0, decimals: 2) <> "×"
  defp scan_factor(_), do: "N/D"
  defp scan_memory(%{"min" => low, "max" => high}), do: "#{low}–#{high}"
  defp scan_memory(_), do: "N/D"

  defp gpu_hours(nil), do: "N/D"
  defp gpu_hours(minutes), do: :erlang.float_to_binary(minutes / 60, decimals: 2)

  def render(assigns) do
    ~H"""
    <header><h1>Capibara Training Studio</h1><p>Control de experimentos HPC</p></header>
    <main>
      <p :if={@error} role="alert" class="error"><%= @error %></p>
      <p :if={@notice} role="status"><%= @notice %></p>
      <p :if={@remote_task} id="remote-busy" role="status">Consulta en curso; puedes seguir navegando.</p>
      <button phx-click="refresh">Actualizar catálogos y experimentos</button>
      <section><h2>Infraestructura</h2>
        <article :for={c <- @clusters}><strong><%= c["id"] %></strong> · hasta <%= c["max_nodes"] %> nodos · <%= c["max_minutes"] %> min por trabajo</article>
        <p>Catálogo configurado; no implica conexión verificada.</p>
        <button phx-click="hpc_profile">Consultar perfil HPC</button>
        <button phx-click="hpc_discovery" disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Descubrir asignaciones SLURM</button>
        <div :if={@hpc_discovery}>
          <h3>Descubrimiento de solo lectura</h3>
          <p>Identidad remota: <%= @hpc_discovery["user"] || "No verificada" %></p>
          <p :for={{name, state} <- @hpc_discovery["checks"]}><%= name %>: <%= state %></p>
          <article :for={a <- @hpc_discovery["associations"]}>
            Cuenta <%= a["account"] %> · Clúster <%= a["cluster"] %> · Partición <%= a["partition"] || "No especificada" %> · QoS <%= Enum.join(a["qos"], ", ") %>
          </article>
          <p>Particiones visibles: <%= Enum.join(@hpc_discovery["visible_partitions"], ", ") %></p>
          <p>La visibilidad no acredita saldo, vigencia, alcance científico ni permiso de envío. No se modifica el perfil.</p>
        </div>
        <button phx-click="hpc_software" disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Descubrir software HPC</button>
        <div :if={@hpc_software}>
          <h3>Software disponible en el clúster</h3>
          <p>Estado: <%= @hpc_software["status"] %> <%= @hpc_software["reason"] || "" %></p>
          <form id="module-preview-form" phx-submit="hpc_module_preview">
          <article :for={{family, versions} <- @hpc_software["modules"]}>
            <strong><%= family %></strong>
            <div :for={version <- versions}>
              <label><input type="checkbox" name="modules[]" value={version} /> <%= version %></label>
              <button type="button" phx-click="hpc_module_details" phx-value-module={version}
                disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Ver requisitos</button>
            </div>
          </article>
          <button type="submit" disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Previsualizar orden de carga</button>
          </form>
          <p>Inventario de solo lectura. No verifica compatibilidad, no carga módulos ni autoriza entrenamientos.</p>
        </div>
        <div :if={@hpc_module_details} id="hpc-module-details">
          <h3>Requisitos: <%= @hpc_module_details["module"] %></h3>
          <p>Estado: <%= @hpc_module_details["status"] %> <%= @hpc_module_details["reason"] || "" %></p>
          <p>Prerrequisitos: <%= Enum.join(@hpc_module_details["prerequisites"], ", ") %></p>
          <p>Dependencias: <%= Enum.join(@hpc_module_details["dependencies"], ", ") %></p>
          <p>Conflictos: <%= Enum.join(@hpc_module_details["conflicts"], ", ") %></p>
          <p>Familias: <%= Enum.join(@hpc_module_details["families"], ", ") %></p>
          <p :if={@hpc_module_details["manual_review_required"]}>Declaraciones no resueltas; requiere revisión manual.</p>
          <p>Metadatos observados; no verifican compatibilidad ni autorizan la carga de módulos.</p>
        </div>
        <div :if={@hpc_module_preview} id="hpc-module-preview">
          <h3>Vista previa del entorno</h3>
          <p>Estado: <%= @hpc_module_preview["status"] %> <%= @hpc_module_preview["reason"] || "" %></p>
          <ol :if={@hpc_module_preview["order"] != []}>
            <li :for={name <- @hpc_module_preview["order"]}><%= name %></li>
          </ol>
          <p :for={issue <- @hpc_module_preview["issues"]}><%= issue["kind"] %>: <%= issue["module"] %> <%= issue["related"] || "" %></p>
          <p>No carga módulos, no valida el runtime ni autoriza entrenamientos.</p>
        </div>
        <button phx-click="hpc_runtime_inventory" disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Comprobar entorno Python/JAX</button>
        <div :if={@hpc_runtime_inventory} id="hpc-runtime-inventory">
          <h3>Entorno configurado · candidato CUDA 12</h3>
          <p>Estado: <%= @hpc_runtime_inventory["status"] %> <%= @hpc_runtime_inventory["reason"] || "" %></p>
          <p>Python: <%= @hpc_runtime_inventory["python"] || "No disponible" %> · objetivo 3.11</p>
          <table :if={@hpc_runtime_inventory["packages"] != []}>
            <thead><tr><th>Paquete</th><th>Objetivo</th><th>Detectado</th><th>Estado</th></tr></thead>
            <tbody><tr :for={row <- @hpc_runtime_inventory["packages"]}>
              <td><%= row["package"] %></td><td><%= row["expected"] %></td>
              <td><%= row["observed"] || "No instalado" %></td><td><%= row["status"] %></td>
            </tr></tbody>
          </table>
          <p>Inventario de metadatos: no importa JAX, no instala paquetes, no verifica GPU ni autoriza entrenamientos.</p>
        </div>
        <button phx-click="runtime_wheelhouses">Consultar wheelhouses autorizados</button>
        <div :if={@runtime_wheelhouses} id="runtime-wheelhouses">
          <h3>Paquetes del runtime</h3>
          <p>En el menú nativo Runtime, selecciona una carpeta de wheels. Se registra su huella sin copiar archivos.</p>
          <p :if={!@runtime_wheelhouses["enabled"]}>Selección local no disponible.</p>
          <p :if={@runtime_wheelhouses["wheelhouses"] == []}>No hay wheelhouses autorizados.</p>
          <article :for={item <- @runtime_wheelhouses["wheelhouses"]}>
            <p>SHA-256: <%= item["manifest_sha256"] %></p>
            <p><%= item["size_bytes"] %> bytes · Selección registrada</p>
            <form phx-submit="runtime_stage" :if={@runtime_transfers && @runtime_transfers["target"]}>
              <p>Destino: <%= @runtime_transfers["target"]["alias"] %> · <%= @runtime_transfers["target"]["root"] %> · límite <%= @runtime_transfers["target"]["max_bytes"] %> bytes</p>
              <input type="hidden" name="input_id" value={item["id"]}/>
              <label><input type="checkbox" name="quota_reviewed" value="yes" required/> He revisado la cuota remota y el espacio disponible.</label>
              <label><input type="checkbox" name="confirmed" value="yes" required/> Autorizo la subida al destino de runtime configurado.</label>
              <button type="submit" disabled={!(@connectivity && @connectivity["remote_enabled"])}>Poner subida en cola</button>
            </form>
          </article>
        </div>
        <button phx-click="source_revisions">Consultar revisiones Git autorizadas</button>
        <div :if={@source_revisions} id="source-revisions">
          <h3>Código fuente</h3>
          <p>Selecciona un repositorio limpio en el menú nativo Runtime y código. Se fija el commit y se valida el archivo sin copiarlo de forma permanente. Revisa que los archivos versionados no contengan secretos.</p>
          <p :if={@source_revisions["sources"] == []}>No hay revisiones Git autorizadas.</p>
          <article :for={item <- @source_revisions["sources"]}>
            <p>Commit: <%= item["commit"] %> · <%= item["size_bytes"] %> bytes</p>
            <p>SHA-256 manifiesto: <%= item["manifest_sha256"] %></p>
            <form phx-submit="runtime_stage" :if={@runtime_transfers && @runtime_transfers["source_target"]}>
              <p>Destino: <%= @runtime_transfers["source_target"]["alias"] %> · <%= @runtime_transfers["source_target"]["root"] %> · límite <%= @runtime_transfers["source_target"]["max_bytes"] %> bytes</p>
              <input type="hidden" name="input_id" value={item["id"]}/>
              <label><input type="checkbox" name="quota_reviewed" value="yes" required/> He revisado la cuota remota y el espacio disponible.</label>
              <label><input type="checkbox" name="confirmed" value="yes" required/> Autorizo la subida de esta revisión de código.</label>
              <button type="submit" disabled={!(@connectivity && @connectivity["remote_enabled"])}>Poner subida de código en cola</button>
            </form>
          </article>
        </div>
        <button phx-click="runtime_transfers">Actualizar transferencias de runtime y código</button>
        <div :if={@runtime_transfers} id="runtime-transfers">
          <h3>Transferencias de runtime y código</h3>
          <p :if={!@runtime_transfers["enabled"]}>Destino de runtime no configurado; no se puede enviar.</p>
          <p :if={@runtime_transfers["tasks"] == []}>No hay transferencias.</p>
          <article :for={task <- @runtime_transfers["tasks"]}>
            <p>Tarea <%= task["id"] %> · <%= task["state"] %> · <%= task["verified_files"] %> archivos verificados</p>
            <p><%= task["verified_bytes"] %> / <%= task["approved_bytes"] %> bytes verificados</p>
            <p :if={task["receipt"]}>Recibo SHA-256: <%= task["receipt"]["manifest_sha256"] %> · No instalado ni ejecutado</p>
            <form :if={task["state"] in ["RUNNING", "UNCERTAIN"]} phx-submit="runtime_verify">
              <input type="hidden" name="task_id" value={task["id"]}/>
              <label><input type="checkbox" name="remote_stopped" value="yes" required/> Confirmo que el proceso remoto anterior terminó.</label>
              <button type="submit" disabled={!(@connectivity && @connectivity["remote_enabled"])}>Verificar destino sin reenviar</button>
            </form>
          </article>
        </div>
        <button phx-click="hpc_transfer_diagnostics" disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Diagnosticar servidor de transferencias</button>
        <div :if={@hpc_transfer_diagnostics} id="hpc-transfer-diagnostics">
          <h3>Conexión de transferencias</h3>
          <p>Estado: <%= @hpc_transfer_diagnostics["status"] %> <%= @hpc_transfer_diagnostics["reason"] || "" %></p>
          <p>Alias: <%= @hpc_transfer_diagnostics["transfer_alias"] || "No configurado" %></p>
          <p>Identidad: <%= @hpc_transfer_diagnostics["identity"] || "No verificada" %></p>
          <p :for={{name, state} <- @hpc_transfer_diagnostics["checks"]}><%= name %>: <%= state %></p>
          <p>Cuota no verificada. No se crean archivos ni se autorizan transferencias.</p>
        </div>
        <button phx-click="hpc_preflight" disabled={@remote_task != nil || !(@connectivity && @connectivity["remote_enabled"])}>Diagnosticar conexión HPC</button>
        <p :if={@hpc_error} role="alert"><%= @hpc_error %></p>
        <div :if={@hpc_profile}>
          <p>Alias SSH: <%= @hpc_profile["ssh_alias"] %> · configuración de solo lectura</p>
          <details><summary>Cuenta, partición, límites y rutas</summary><pre><%= Jason.encode!(@hpc_profile["cluster"], pretty: true) %></pre></details>
        </div>
        <div :if={@hpc_preflight}>
          <p :for={check <- @hpc_preflight["checks"]}><%= check["check"] %>: <%= check["status"] %></p>
          <p>Diagnóstico de solo lectura; no autoriza envíos ni verifica cuenta/QoS.</p>
        </div>
      </section>
      <section id="hpc-budget"><h2>Presupuesto HPC</h2>
        <p>Reservas acumuladas locales; no es el saldo oficial BSC ni consumo efectivo.</p>
        <button phx-click="budget">Actualizar presupuesto</button>
        <p :if={@budget_error} role="alert"><%= @budget_error %></p>
        <div :if={@budget}>
          <p>Presupuesto configurado: <%= gpu_hours(@budget["total_gpu_minutes"]) %> GPU-h</p>
          <p>Reservado: <%= gpu_hours(@budget["reserved_gpu_minutes"]) %> GPU-h</p>
          <p>Disponible para reservar: <%= gpu_hours(@budget["remaining_gpu_minutes"]) %> GPU-h</p>
          <p>Sin recibo confirmado: <%= gpu_hours(@budget["unconfirmed_gpu_minutes"]) %> GPU-h</p>
          <p :if={@budget["over_budget"]} role="alert">Reservas superiores al límite configurado.</p>
          <p :if={@budget["legacy_unaccounted_jobs"] > 0} role="alert">Existen trabajos antiguos sin reserva conciliada.</p>
          <p>Consumo efectivo: no conciliado.</p>
          <meter :if={is_number(@budget["total_gpu_minutes"])} min="0" max={@budget["total_gpu_minutes"]} value={min(@budget["reserved_gpu_minutes"], @budget["total_gpu_minutes"])}></meter>
          <details><summary>Primeras 50 reservas (<%= @budget["count"] %> totales)</summary>
            <table><thead><tr><th>Experimento</th><th>Intento</th><th>GPU-h</th><th>SLURM</th></tr></thead>
              <tbody><tr :for={r <- @budget["reservations"]}><td><%= r["experiment_id"] %></td><td><%= r["attempt"] %></td><td><%= gpu_hours(r["gpu_minutes"]) %></td><td><%= r["job_id"] || "Sin recibo" %></td></tr></tbody>
            </table>
          </details>
        </div>
        <form phx-submit="budget_estimate">
          <label>Nodos<input name="allocation[nodes]" type="number" min="1" value="1" required/></label>
          <label>Minutos<input name="allocation[minutes]" type="number" min="1" value="30" required/></label>
          <button type="submit">Estimar reserva</button>
        </form>
        <p :if={@budget_estimate}>Estimación: <%= gpu_hours(@budget_estimate["requested_gpu_minutes"]) %> GPU-h · <%= if @budget_estimate["fits"], do: "Dentro del presupuesto observado", else: "Presupuesto insuficiente o no conciliado" %>. No reserva recursos.</p>
      </section>
      <section id="connectivity"><h2>Conectividad HPC</h2>
        <button phx-click="connectivity_refresh">Actualizar política</button>
        <p :if={@connectivity_error} role="alert"><%= @connectivity_error %></p>
        <p :if={is_nil(@connectivity)}>Estado de autorización desconocido.</p>
        <div :if={@connectivity && @connectivity["scope"] == "local_controller"}>
          <p><%= if @connectivity["remote_enabled"], do: "Conexión remota autorizada", else: "Modo offline" %></p>
          <p>La autorización no confirma disponibilidad de MareNostrum 5.</p>
          <button :if={!@connectivity["remote_enabled"]} phx-click="connectivity_ask">Autorizar conexión</button>
          <button :if={@connectivity["remote_enabled"]} phx-click="connectivity_disable">Activar modo offline</button>
          <button :if={@connectivity["remote_enabled"]} phx-click="hpc_preflight" disabled={@remote_task != nil}>Comprobar HPC</button>
          <div :if={@connectivity_confirm}>
            <p>Autorizar conexión permite ejecutar transferencias previamente encoladas. No envía entrenamientos automáticamente.</p>
            <button phx-click="connectivity_enable">Confirmar autorización</button>
            <button phx-click="connectivity_dismiss">Cancelar</button>
          </div>
          <p>El modo offline no cancela trabajos SLURM ni operaciones SSH ya iniciadas.</p>
        </div>
        <p :if={@connectivity && @connectivity["scope"] != "local_controller"}>Política no gestionada en este despliegue.</p>
      </section>
      <section id="registry-publications"><h2>Publicación científica privada</h2>
        <button phx-click="registry_list">Consultar cola GitHub</button>
        <p :if={@registry_error} role="alert"><%= @registry_error %></p>
        <article :for={item <- @registry_items}>
          <p><%= item["sha256"] %> · <%= item["state"] %></p>
          <p :if={item["remote_commit"]}>Commit verificado: <%= item["remote_commit"] %></p>
          <button :if={@registry_enabled && @connectivity && @connectivity["remote_enabled"] && item["state"] in ["PENDING","PUBLISHING"]} disabled={@remote_task != nil} phx-click="registry_ask" phx-value-digest={item["sha256"]} phx-value-action={if item["state"] == "PENDING", do: "publish", else: "reconcile"}><%= if item["state"] == "PENDING", do: "Publicar", else: "Verificar recibo remoto" %></button>
        </article>
        <div :if={@registry_confirm}>
          <p>Confirmar operación sobre <%= elem(@registry_confirm,0) %> en el registro privado designado.</p>
          <button phx-click="registry_confirm" disabled={@remote_task != nil}>Confirmar</button>
          <button phx-click="registry_dismiss">Cancelar</button>
        </div>
      </section>
      <section id="worker-status"><h2>Estado operativo local</h2>
        <button phx-click="worker_status">Actualizar estado de colas</button>
        <p :if={@worker_error} role="alert"><%= @worker_error %></p>
        <div :if={@worker_status}>
          <p :if={@worker_status["dispatch_blocked"]}>Hay operaciones sin resolver. No se debe repetir una tarea incierta automáticamente.</p>
          <p>Estado persistido en SQLite; no demuestra que un proceso siga vivo.</p>
          <article :for={{kind, queue} <- @worker_status["queues"]}>
            <h3><%= kind %></h3>
            <p :for={{state, count} <- queue["counts"]}><%= state %>: <%= count %></p>
            <div :for={task <- queue["unresolved"]}>Operación #<%= task["id"] %> · <%= task["state"] %>
              <button :if={kind == "cpu"} phx-click="cpu_reconcile_ask" phx-value-id={task["id"]}>Recuperar resultados CPU</button>
              <button :if={kind == "dataset"} phx-click="worker_ask" phx-value-id={task["id"]} phx-value-action="reconcile">Recuperar recibo</button>
              <button :if={kind == "dataset" && @connectivity && @connectivity["remote_enabled"]} phx-click="worker_ask" phx-value-id={task["id"]} phx-value-action="resume">Autorizar reanudación</button>
            </div>
          </article>
        </div>
        <div :if={@worker_confirm}>
          <p>Operación #<%= elem(@worker_confirm,0) %></p>
          <p :if={elem(@worker_confirm,1) == "resume"}>Confirma únicamente si has comprobado que la transferencia remota anterior terminó. El worker verificará los archivos existentes.</p>
          <p :if={elem(@worker_confirm,1) == "cpu-reconcile"}>Verificar resultados completos del ledger sin repetir procesamiento.</p>
          <p :if={elem(@worker_confirm,1) == "reconcile"}>Recuperar solo un recibo persistido, sin conexión SSH.</p>
          <button phx-click="worker_confirm">Confirmar</button><button phx-click="worker_dismiss">Cancelar</button>
        </div>
      </section>
      <section id="cpu-preparation"><h2>Preparación CPU local</h2>
        <button phx-click="cpu_options">Consultar entradas autorizadas</button>
        <button phx-click="cpu_tasks">Consultar operaciones CPU</button>
        <p :if={@cpu_error} role="alert"><%= @cpu_error %></p>
        <form :if={@cpu_options && @cpu_options["enabled"]} phx-submit="cpu_prepare">
          <label>Documentos<select multiple name="cpu[documents][]" required><option :for={d <- @cpu_options["documents"]} value={d}><%= d %></option></select></label>
          <label>SentencePiece<select name="cpu[model]" required><option :for={m <- @cpu_options["models"]} value={m}><%= m %></option></select></label>
          <label>Tokens por shard<input type="number" name="cpu[shard_tokens]" value="1000000" min="2" max="10000000" required/></label>
          <p>Normalización NFC · deduplicación exacta · CPU únicamente.</p>
          <button type="submit">Encolar preparación</button>
        </form>
        <p :if={@cpu_options && !@cpu_options["enabled"]}>Preparación local deshabilitada.</p>
        <article :for={task <- @cpu_tasks}><p>#<%= task["id"] %> · <%= task["state"] %></p><p :if={task["dataset_sha256"]}>Dataset: <%= task["dataset_sha256"] %></p></article>
      </section>
      <section id="dataset-lifecycle"><h2>Ciclo de vida de datasets</h2>
        <button phx-click="dataset_lifecycle">Consultar catálogo local y GPFS</button>
        <p :if={@dataset_error} role="alert"><%= @dataset_error %></p>
        <div :if={@dataset_lifecycle}>
          <p :if={!@dataset_lifecycle["enabled"]}>Modo gestionado deshabilitado.</p>
          <table :if={@dataset_lifecycle["enabled"]}><thead><tr><th>SHA-256</th><th>Propietario</th><th>Estado</th></tr></thead>
          <tbody><tr :for={d <- @dataset_lifecycle["datasets"]}><td><%= d["digest"] %></td><td><%= d["owner"] %></td><td><%= d["state"] %></td><td><button :if={d["owner"] == "local" and d["state"] == "LOCAL"} phx-click="ask_dataset_task" phx-value-digest={d["digest"]} phx-value-action="stage">Preparar transferencia</button><button :if={d["owner"] == "local" and d["state"] == "REMOTE_VERIFIED"} phx-click="ask_dataset_task" phx-value-digest={d["digest"]} phx-value-action="handoff">Traspasar propiedad</button></td></tr></tbody></table>
          <p>Las acciones se encolan; ningún archivo local se elimina.</p>
          <div :if={@dataset_confirm}><p>Confirmar operación <%= elem(@dataset_confirm, 1) %> sobre <%= elem(@dataset_confirm, 0) %></p><button phx-click="confirm_dataset_task">Confirmar cola</button><button phx-click="dismiss_dataset_task">Cancelar</button></div>
          <button phx-click="dataset_tasks">Consultar cola</button>
          <div :if={@dataset_tasks}><p :for={task <- @dataset_tasks["tasks"]}>#<%= task["id"] %> · <%= task["action"] %> · <%= task["state"] %></p></div>
        </div>
      </section>
      <section><h2>Nuevo experimento</h2>
        <form phx-submit="create">
          <label>Dataset<select name="experiment[dataset_id]" required><option :for={d <- @datasets} value={d["id"]}><%= d["id"] %></option></select></label>
          <label>Modelo<select name="experiment[preset]"><option :for={p <- ~w(small medium large)} value={p}><%= p %></option></select></label>
          <label>Precisión<select name="experiment[precision]"><option value="bf16">bf16</option><option value="fp32">fp32</option></select></label>
          <label :for={{k, v, title} <- [{"seq_len",128,"Contexto"},{"batch_per_device",1,"Batch por GPU"},{"accumulation",4,"Acumulación"},{"max_steps",100,"Pasos"},{"save_every",20,"Guardar cada"},{"nodes",1,"Nodos"},{"minutes",30,"Minutos"},{"seed",42,"Semilla"}]}>
            <%= title %><input type="number" name={"experiment[#{k}]"} value={v} required min={if k == "seed", do: 0, else: 1}/>
          </label>
          <label>Learning rate<input name="experiment[learning_rate]" type="number" step="any" value="0.0001" required/></label>
          <button type="submit" disabled={@datasets == []}>Crear borrador</button>
        </form>
      </section>
      <section><h2>Experimentos recientes</h2>
        <p :if={@experiments == []}>No hay experimentos cargados.</p>
        <article :for={e <- @experiments}><button phx-click="select" phx-value-id={e["id"]}><%= e["id"] %></button> <%= e["state"] %> · <%= e["specification"]["preset"] %> <button :if={e["job_id"]} phx-click="compare_toggle" phx-value-id={e["id"]}><%= if e["id"] in @compare_ids, do: "Quitar comparación", else: "Comparar" %></button></article>
        <button phx-click="compare" disabled={length(@compare_ids) < 2}>Comparar seleccionados (máx. 4)</button>
        <button phx-click="research" disabled={length(@compare_ids) < 2 or @remote_task != nil}>Comparación científica</button>
        <section :if={@research} id="research-dashboard">
          <h3>Research Dashboard</h3>
          <p>Ventanas recientes de entrenamiento; no son métricas de validación.</p>
          <p>Comparabilidad loss: <%= @research["comparability"]["reason"] %></p>
          <article :for={series <- @research["series"]}>
            <h4><%= series["id"] %> · intento <%= series["attempt"] %> · SLURM <%= series["job_id"] %></h4>
            <p>GPU asignadas: <%= series["allocated_gpus"] %> · mediana tokens/s: <%= series["median_tokens_per_second"] || "N/D" %></p>
            <p>GPU-h por millón de tokens (estimación): <%= series["estimated_gpu_hours_per_million_tokens"] || "N/D" %></p>
            <p :if={series["error"]}><%= series["error"] %></p>
            <svg :if={series["points"] != []} viewBox="0 0 600 200" role="img" aria-label="Loss individual, escala independiente" style="width:100%;max-height:200px">
              <polyline points={loss_polyline(series["points"])} fill="none" stroke="#5eead4" stroke-width="2"/>
            </svg>
            <p>Escala individual, no comparar visualmente alturas entre gráficos.</p>
            <details><summary>Hiperparámetros</summary><pre><%= Jason.encode!(series["specification"], pretty: true) %></pre></details>
          </article>
        </section>
        <pre :if={@comparison}><%= Jason.encode!(@comparison, pretty: true) %></pre>
      </section>
      <section id="scan-profiles">
        <h2>Perfiles experimentales XLA</h2>
        <p>Consulta local del catálogo. Pega el objetivo JSON recién capturado en un acelerador autorizado; no incluyas credenciales.</p>
        <form id="scan-profile-form" phx-change="scan_profile_edit" phx-submit="scan_profile_lookup">
          <label>Objetivo JSON<textarea name="target_json" rows="6" maxlength="16384" required phx-debounce="300"><%= @scan_target %></textarea></label>
          <label>Contrastar con intento
            <select name="attempt_number">
              <option value="" selected={@scan_attempt == ""}>Solo objetivo (sin experimento)</option>
              <option :for={a <- @attempts} :if={a["job_id"]} value={a["number"]} selected={@scan_attempt == to_string(a["number"])}>Intento <%= a["number"] %> · SLURM <%= a["job_id"] %></option>
            </select>
          </label>
          <button type="submit">Consultar perfil XLA</button>
        </form>
        <p :if={@scan_error} role="alert" class="error"><%= @scan_error %></p>
        <div :if={@scan_result} id="scan-profile-result">
          <h3>Resultado de solo lectura</h3>
          <p>Objetivo: <%= @scan_result["target"]["environment"]["device_kind"] %> · <%= @scan_result["target"]["key"]["dtype"] %> · batch <%= @scan_result["target"]["key"]["batch"] %> · contexto <%= @scan_result["target"]["key"]["length"] %> · D <%= @scan_result["target"]["key"]["dim"] %> · N <%= @scan_result["target"]["key"]["state_size"] %></p>
          <p>Revisión: <code><%= @scan_result["target"]["environment"]["revision"] %></code></p>
          <p>Presupuesto de coeficientes: <%= @scan_result["target"]["coefficient_budget"] %> bytes</p>
          <div :if={@scan_result["target"]["topology"]}>
            <p>Topología: <%= @scan_result["target"]["topology"]["global_device_count"] %> dispositivos · batch global <%= @scan_result["target"]["topology"]["global_batch"] %> · <%= @scan_result["target"]["topology"]["execution_class"] %></p>
            <p :if={@scan_result["target"]["topology"]["execution_class"] == "cpu_simulated"}>Dispositivos CPU lógicos: simulación, no aceleradores físicos.</p>
          </div>
          <div :if={@scan_result["compatibility"]["status"] == "blocked"}>
            <p role="alert">Sin recomendación para el intento <%= @scan_result["attempt"]["number"] %>.</p>
            <ul><li :for={reason <- @scan_result["compatibility"]["reasons"]}><%= scan_reason(reason) %></li></ul>
            <p :if={@scan_result["compatibility"]["observation_sha256"]}>Observación SHA-256: <code><%= @scan_result["compatibility"]["observation_sha256"] %></code></p>
          </div>
          <div :if={@scan_result["recommendation"]} id="scan-profile-recommendation">
            <p>Consulta del objetivo, no vinculado a un entrenamiento.</p>
            <p>Recomendación experimental: <strong><%= @scan_result["recommendation"]["selected"]["mode"] %></strong> · <%= scan_reason(@scan_result["recommendation"]["reason"]) %></p>
            <p>Bloque: <%= @scan_result["recommendation"]["selected"]["chunk_size"] %> · semillas: <%= length(@scan_result["recommendation"]["seeds"]) %></p>
            <div class="scan-comparison" :if={@scan_result["recommendation"]["candidates"] != []}>
              <table>
                <thead><tr><th>Plan</th><th>Mediana (ms)</th><th>Peor semilla / secuencial</th><th>Coeficientes (B)</th><th>Estimación compilador (B)</th><th>Elegible</th></tr></thead>
                <tbody>
                  <tr :for={row <- @scan_result["recommendation"]["candidates"]}>
                    <td><%= row["plan"]["mode"] %> · <%= row["plan"]["chunk_size"] %></td>
                    <td><%= scan_ms(row["median_seed_seconds"]) %></td>
                    <td><%= scan_ratio(row["worst_seed_ratio"]) %></td>
                    <td><%= row["plan"]["coefficient_bytes"] %></td>
                    <td><%= scan_memory(row["compiler_estimated_data_bytes"]) %></td>
                    <td><%= if row["eligible"], do: "Sí", else: "No" %></td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div :if={@scan_result["recommendation"]["distributed"]} id="scan-distributed-results">
              <h4>Comparación multidispositivo · carga global fija</h4>
              <p>Un dispositivo: <%= scan_ms(@scan_result["recommendation"]["distributed"]["single_device_median_seed_seconds"]) %> ms · varios: <%= scan_ms(@scan_result["recommendation"]["distributed"]["multi_device_median_seed_seconds"]) %> ms</p>
              <p>Speedup pareado: <%= scan_factor(@scan_result["recommendation"]["distributed"]["median_paired_speedup"]) %> · eficiencia: <%= scan_ratio(@scan_result["recommendation"]["distributed"]["median_paired_efficiency"]) %></p>
              <p>Colectivo pmean: <%= scan_ms(@scan_result["recommendation"]["distributed"]["collective_median_seed_seconds"]) %> ms · control local: <%= scan_ms(@scan_result["recommendation"]["distributed"]["local_control_median_seed_seconds"]) %> ms · carga lógica: <%= @scan_result["recommendation"]["distributed"]["logical_payload_bytes_per_device"] %> bytes por dispositivo</p>
              <p>Microbenchmark sintético, no velocidad de entrenamiento ni tráfico físico de red.</p>
            </div>
            <details :if={@scan_result["recommendation"]["evidence_sha256"] != []}>
              <summary>Evidencia SHA-256 por semilla</summary>
              <p :for={{seed, sha} <- Enum.zip(@scan_result["recommendation"]["seeds"], @scan_result["recommendation"]["evidence_sha256"])}>Semilla <%= seed %> · <code><%= sha %></code></p>
            </details>
          </div>
          <p>Pico físico de memoria: no medido. Las cifras del compilador son estimaciones, no consumo del dispositivo.</p>
        </div>
        <p>La recomendación no activa Pallas, no aplica perfiles al runtime y no autoriza ni envía trabajos.</p>
      </section>
      <section :if={@selected}><h2>Detalle del experimento</h2>
        <p><%= @selected["id"] %> · <%= @selected["state"] %></p>
        <p>SLURM original: <%= @selected["job_id"] || "Sin ID confirmado" %></p>
        <h3>Linaje de intentos</h3>
        <button phx-click="attempts">Actualizar intentos</button>
        <p :if={!@recovery_enabled}>Recuperación remota deshabilitada por el servidor.</p>
        <article :for={a <- @attempts}>
          Intento <%= a["number"] %> · <%= a["state"] %> · SLURM <%= a["job_id"] || "sin recibo" %>
          <span :if={a["parent_number"]}> · origen <%= a["parent_number"] %> / paso <%= a["checkpoint_step"] %></span>
        </article>
        <button :if={recovery_pending?(assigns)} phx-click="reconcile_recovery">Reconciliar recibo</button>
        <section id="scientific-registry">
          <h3>Registro científico HPC</h3>
          <p>Observaciones por intento; no constituyen una certificación independiente.</p>
          <p :if={@science_error} role="alert"><%= @science_error %></p>
          <button phx-click="science_evidence" disabled={@remote_task != nil}>Consultar evidencias locales</button>
          <div :for={a <- @attempts}>
            <button :if={a["job_id"]} phx-click="science_ingest" disabled={@remote_task != nil} phx-value-number={a["number"]}>Obtener evidencia intento <%= a["number"] %></button>
          </div>
          <details :if={@evidence != []}><summary>Evidencias almacenadas</summary><pre><%= Jason.encode!(@evidence, pretty: true) %></pre></details>
          <button phx-click="science_preview" disabled={@remote_task != nil}>Preparar manifiesto v2</button>
          <div :if={@scientific_snapshot}>
            <p>SHA-256: <%= @scientific_snapshot["sha256"] %></p>
            <details><summary>Revisar contenido científico</summary><pre><%= Jason.encode!(@scientific_snapshot["manifest"], pretty: true) %></pre></details>
            <p>Solo se guarda en la cola SQLite el manifiesto revisado. No se publica en GitHub ni se ejecuta computación.</p>
            <button phx-click="science_queue" disabled={@remote_task != nil}>Confirmar y guardar en cola local</button>
          </div>
          <p :if={@publication}>Estado de publicación: <%= @publication["state"] %></p>
        </section>
        <pre><%= Jason.encode!(@selected["specification"], pretty: true) %></pre>
        <button :if={@selected["state"] == "DRAFT"} phx-click="ask" phx-value-action="submit">Enviar entrenamiento</button>
        <button :if={@selected["job_id"]} phx-click="status" disabled={recovery_pending?(assigns)}>Consultar SLURM</button>
        <button :if={@selected["job_id"]} phx-click="ask" phx-value-action="cancel" disabled={recovery_pending?(assigns)}>Cancelar trabajo</button>
        <div :if={@confirm} role="alert"><p>Confirmar <%= @confirm %> para este experimento.<span :if={@confirm == "recover"}> Checkpoint paso <%= @recovery_step %>; nuevo intento con presupuesto independiente.</span> El envío consume recursos asignados.</p><button phx-click="confirm">Confirmar</button><button phx-click="dismiss">Volver</button></div>
        <pre :if={@status}><%= Jason.encode!(@status, pretty: true) %></pre>
        <div :if={@selected["job_id"]}>
          <h3>Monitor de entrenamiento</h3>
          <button phx-click="monitor" disabled={@remote_task != nil}>Actualizar métricas</button>
          <button phx-click="polling"><%= if @polling, do: "Detener actualización", else: "Actualizar cada 15 s" %></button>
          <p :if={@monitor_error} role="alert"><%= @monitor_error %> · los datos previos pueden estar desactualizados.</p>
          <p :if={@metrics == []}>Sin métricas disponibles.</p>
          <div :if={@metrics != []}>
            <p>Último paso: <%= List.last(@metrics)["step"] %> · loss: <%= List.last(@metrics)["loss"] %> · perplexity: <%= List.last(@metrics)["perplexity"] || "N/D" %></p>
            <p>Tokens/s: <%= List.last(@metrics)["tokens_per_second"] %> · tokens/s por GPU asignada: <%= List.last(@metrics)["tokens_per_second_per_gpu"] %></p>
            <svg viewBox="0 0 600 200" role="img" aria-label="Loss por paso, ventana reciente" style="width:100%;max-height:250px">
              <polyline points={loss_polyline(@metrics)} fill="none" stroke="#5eead4" stroke-width="2"/>
            </svg>
            <p>Ventana reciente · escala automática · no es historial completo.</p>
          </div>
          <button phx-click="logs" disabled={@remote_task != nil} phx-value-stream="out">Último stdout</button>
          <button phx-click="logs" disabled={@remote_task != nil} phx-value-stream="err">Último stderr</button>
          <pre :if={@logs}><%= @logs %></pre>
          <h3>Checkpoints y recursos</h3>
          <button :for={a <- @attempts} :if={a["job_id"] && a["state"] in ["COMPLETED","FAILED","CANCELLED","TIMEOUT","PREEMPTED"]} phx-click="reconcile_accounting" phx-value-number={a["number"]} disabled={@remote_task != nil}>Conciliar contabilidad intento <%= a["number"] %></button>
          <p>La conciliación no libera reservas automáticamente.</p>
          <button phx-click="inspect" disabled={@remote_task != nil} phx-value-kind="checkpoints">Consultar checkpoints</button>
          <button phx-click="inspect" disabled={@remote_task != nil} phx-value-kind="accounting">Consultar consumo SLURM</button>
          <p>La presencia de metadatos no certifica que un checkpoint sea recuperable.</p>
          <div :if={can_recover?(assigns)}>
            <button :for={cp <- @checkpoints || []} :if={cp["metadata_present"]} phx-click="ask_recover" phx-value-step={cp["step"]}>Recuperar paso <%= cp["step"] %></button>
          </div>
          <pre :if={@checkpoints != nil}><%= Jason.encode!(@checkpoints, pretty: true) %></pre>
          <pre :if={@accounting != nil}><%= Jason.encode!(@accounting, pretty: true) %></pre>
        </div>
      </section>
    </main>
    """
  end
end
