defmodule TrainingStudioWeb.DashboardLive do
  use Phoenix.LiveView, layout: false
  alias TrainingStudio.ApiClient

  def mount(_params, %{"operator" => true}, socket) do
    socket = assign(socket, experiments: [], datasets: [], clusters: [], selected: nil,
      status: nil, error: nil, notice: nil, busy: false, confirm: nil)
    {:ok, if(connected?(socket), do: refresh(socket), else: socket)}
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

  def handle_event("refresh", _, socket), do: {:noreply, refresh(socket)}
  def handle_event("create", %{"experiment" => params}, socket) do
    try do
      body = Map.take(params, ["dataset_id", "preset", "precision"])
      body = Enum.reduce(~w(seq_len batch_per_device accumulation max_steps save_every nodes minutes seed),
        body, fn k, acc -> Map.put(acc, k, String.to_integer(Map.fetch!(params, k))) end)
      body = Map.put(body, "learning_rate", String.to_float(Map.fetch!(params, "learning_rate")))
      case ApiClient.request(:post, "/experiments", body) do
        {:ok, exp} -> {:noreply, refresh(assign(socket, selected: exp, status: nil, notice: "Borrador creado"))}
        {:error, e} -> {:noreply, assign(socket, :error, e)}
      end
    rescue
      _ -> {:noreply, assign(socket, :error, "Parámetros numéricos inválidos")}
    end
  end
  def handle_event("select", %{"id" => id}, socket) do
    case Enum.find(socket.assigns.experiments, &(&1["id"] == id)) do
      nil -> {:noreply, socket}
      exp -> {:noreply, assign(socket, selected: exp, status: nil, confirm: nil)}
    end
  end
  def handle_event("ask", %{"action" => action}, socket) when action in ["submit", "cancel"] do
    {:noreply, assign(socket, :confirm, action)}
  end
  def handle_event("dismiss", _, socket), do: {:noreply, assign(socket, :confirm, nil)}
  def handle_event("confirm", _, %{assigns: %{selected: %{"id" => id}, confirm: action}} = socket)
      when action in ["submit", "cancel"] do
    socket = assign(socket, confirm: nil, error: nil, notice: nil)
    case ApiClient.request(:post, "/experiments/#{id}/#{action}") do
      {:ok, _} ->
        socket = refresh(socket)
        exp = Enum.find(socket.assigns.experiments, &(&1["id"] == id)) || socket.assigns.selected
        {:noreply, assign(socket, selected: exp, notice: "Solicitud aceptada; consultar estado SLURM")}
      {:error, e} -> {:noreply, assign(refresh(socket), :error, e)}
    end
  end
  def handle_event("status", _, %{assigns: %{selected: %{"id" => id}}} = socket) do
    case ApiClient.request(:get, "/experiments/#{id}/status") do
      {:ok, status} -> {:noreply, assign(socket, status: status, error: nil)}
      {:error, e} -> {:noreply, assign(socket, :error, e)}
    end
  end
  def handle_event(_, _, socket), do: {:noreply, socket}

  def render(assigns) do
    ~H"""
    <header><h1>Capibara Training Studio</h1><p>Control de experimentos HPC</p></header>
    <main>
      <p :if={@error} role="alert" class="error"><%= @error %></p>
      <p :if={@notice} role="status"><%= @notice %></p>
      <button phx-click="refresh">Actualizar catálogos y experimentos</button>
      <section><h2>Infraestructura</h2>
        <article :for={c <- @clusters}><strong><%= c["id"] %></strong> · hasta <%= c["max_nodes"] %> nodos · <%= c["max_minutes"] %> min por trabajo</article>
        <p>Catálogo configurado; no implica conexión verificada.</p>
      </section>
      <section><h2>Nuevo experimento</h2>
        <form phx-submit="create">
          <label>Dataset<select name="experiment[dataset_id]" required><option :for={d <- @datasets} value={d["id"]}><%= d["id"] %></option></select></label>
          <label>Modelo<select name="experiment[preset]"><option :for={p <- ~w(small medium large)}><%= p %></option></select></label>
          <label>Precisión<select name="experiment[precision]"><option>bf16</option><option>fp32</option></select></label>
          <label :for={{k, v, title} <- [{"seq_len",128,"Contexto"},{"batch_per_device",1,"Batch por GPU"},{"accumulation",4,"Acumulación"},{"max_steps",100,"Pasos"},{"save_every",20,"Guardar cada"},{"nodes",1,"Nodos"},{"minutes",30,"Minutos"},{"seed",42,"Semilla"}]}>
            <%= title %><input type="number" name={"experiment[#{k}]"} value={v} required min={if k == "seed", do: 0, else: 1}/>
          </label>
          <label>Learning rate<input name="experiment[learning_rate]" type="number" step="any" value="0.0001" required/></label>
          <button type="submit" disabled={@datasets == []}>Crear borrador</button>
        </form>
      </section>
      <section><h2>Experimentos recientes</h2>
        <p :if={@experiments == []}>No hay experimentos cargados.</p>
        <article :for={e <- @experiments}><button phx-click="select" phx-value-id={e["id"]}><%= e["id"] %></button> <%= e["state"] %> · <%= e["specification"]["preset"] %></article>
      </section>
      <section :if={@selected}><h2>Detalle del experimento</h2>
        <p><%= @selected["id"] %> · <%= @selected["state"] %></p>
        <p>SLURM: <%= @selected["job_id"] || "Sin ID confirmado" %></p>
        <pre><%= Jason.encode!(@selected["specification"], pretty: true) %></pre>
        <button :if={@selected["state"] == "DRAFT"} phx-click="ask" phx-value-action="submit">Enviar entrenamiento</button>
        <button :if={@selected["job_id"]} phx-click="status">Consultar SLURM</button>
        <button :if={@selected["job_id"]} phx-click="ask" phx-value-action="cancel">Cancelar trabajo</button>
        <div :if={@confirm} role="alert"><p>Confirmar <%= @confirm %> para este experimento. El envío consume recursos asignados.</p><button phx-click="confirm">Confirmar</button><button phx-click="dismiss">Volver</button></div>
        <pre :if={@status}><%= Jason.encode!(@status, pretty: true) %></pre>
      </section>
    </main>
    """
  end
end
