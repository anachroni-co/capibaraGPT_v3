defmodule TrainingStudioWeb.HttpIntegrationTest do
  use ExUnit.Case, async: false
  import Phoenix.ConnTest
  import Phoenix.LiveViewTest
  import Plug.Conn
  @endpoint TrainingStudioWeb.Endpoint
  if System.get_env("CAPIBARA_CI_SIMULATED") != "1" do
    @moduletag :skip
  end

  test "operator creates, submits, monitors and cancels through real HTTP" do
    token = System.fetch_env!("TRAINING_API_TOKEN")
    password = System.fetch_env!("STUDIO_PASSWORD")
    base = System.fetch_env!("TRAINING_API_URL")
    assert {:ok, %{status: 401}} = Req.get(base <> "/clusters", retry: false)
    conn = build_conn() |> put_req_header("authorization", "Basic " <> Base.encode64("operator:" <> password))
    {:ok, view, html} = live(conn, "/")
    assert html =~ "marenostrum5"
    assert html =~ "ci-corpus"
    refute html =~ token
    render_click(view, "hpc_software")
    assert render_async(view, 5000) =~ "python/3.11.5-gcc"
    view |> element("button[phx-value-module='python/3.11.5-gcc']") |> render_click()
    assert render_async(view, 5000) =~ "Prerrequisitos: hdf5, mkl"
    render_submit(view, "hpc_module_preview", %{"modules" => ["python/3.11.5-gcc", "mkl/2025.2", "hdf5/1.14.1-2"]})
    assert render_async(view, 5000) =~ "Estado: preview"
    assert has_element?(view, "#hpc-module-preview li", "python/3.11.5-gcc")
    render_click(view, "hpc_transfer_diagnostics")
    assert render_async(view, 5000) =~ "dedicated_alias_not_configured"
    render_click(view, "hpc_runtime_inventory")
    assert render_async(view, 5000) =~ "matches_candidate"
    assert has_element?(view, "#hpc-runtime-inventory td", "jax-cuda12-plugin")
    assert render_click(view, "runtime_wheelhouses") =~ "No hay wheelhouses autorizados."
    assert render_click(view, "source_revisions") =~ "No hay revisiones Git autorizadas."
    assert render_click(view, "runtime_transfers") =~ "Destino de runtime no configurado"
    target = %{
      schema_version: 1,
      key: %{platform: "gpu", device_kind: "CI simulated GPU", runtime_id: "ci-simulated|jax=0.4.38|jaxlib=0.4.38",
        batch: 1, length: 16, dim: 4, state_size: 8, dtype: "float32", workload: "forward_backward"},
      environment: %{revision: String.duplicate("a", 40), runtime_id: "ci-simulated", platform: "gpu", device_kind: "CI simulated GPU",
        versions: %{jax: "0.4.38", jaxlib: "0.4.38", libtpu: nil}, process_count: 1, device_count: 1},
      coefficient_budget: 4096, requested_chunks: [4, 8], repetitions: 3
    }
    target_json = Jason.encode!(target)
    assert {:ok, %{status: 401}} = Req.post(base <> "/research/scan-profiles/recommend",
      json: %{target_json: target_json, attempt: nil}, retry: false)
    result = view |> form("#scan-profile-form", target_json: target_json, attempt_number: "") |> render_submit()
    assert result =~ "Mejora consistente en todas las semillas"
    assert result =~ "Pico físico de memoria: no medido"
    assert has_element?(view, "#scan-profile-recommendation strong", "chunked")
    assert has_element?(view, "#scan-profile-recommendation td", "330–330")
    assert has_element?(view, "#scan-profile-recommendation summary", "Evidencia SHA-256 por semilla")
    refute result =~ token
    multid = %{target | schema_version: 2, environment: %{target.environment | device_count: 2}}
      |> Map.put(:topology, %{scheme: "pmap_data_parallel_shared_a_fp32", execution_class: "gpu_hardware",
        axis: "data", local_device_count: 2, global_device_count: 2, global_batch: 2,
        devices: Enum.map(0..1, &%{id: &1, process_index: 0, device_kind: "CI simulated GPU", coords: nil, core_on_chip: nil})})
    html = view |> form("#scan-profile-form", target_json: Jason.encode!(multid), attempt_number: "") |> render_submit()
    assert html =~ "Comparación multidispositivo · carga global fija"
    assert html =~ "Speedup pareado: 2.00×"
    assert has_element?(view, "#scan-distributed-results")
    render_change(view, "scan_profile_edit", %{"target_json" => target_json, "attempt_number" => ""})
    refute has_element?(view, "#scan-profile-result")
    assert render_click(view, "budget") =~ "Disponible para reservar: 8.00 GPU-h"
    assert view |> form("form[phx-submit=budget_estimate]", allocation: %{nodes: "1", minutes: "30"}) |> render_submit() =~ "Estimación: 2.00 GPU-h"

    html = view |> form("form[phx-submit=create]", experiment: %{
      dataset_id: "ci-corpus", preset: "small", precision: "bf16",
      seq_len: "128", batch_per_device: "1", accumulation: "4",
      max_steps: "100", save_every: "20", nodes: "1", minutes: "30",
      seed: "42", learning_rate: "0.0001"
    }) |> render_submit()
    assert html =~ "Borrador creado"
    assert html =~ "DRAFT"
    assert view |> element("button[phx-value-action=submit]") |> render_click() =~ "Confirmar"
    assert view |> element("button[phx-click=confirm]") |> render_click() =~ "SUBMITTED"
    assert render_click(view, "status") =~ "RUNNING"
    render_click(view, "monitor")
    assert render_async(view, 5000) =~ "2.5"

    {:ok, experiments} = TrainingStudio.ApiClient.request(:get, "/experiments")
    assert [%{"id" => id, "job_id" => job}] = experiments
    assert is_binary(job)
    assert {:error, "API HTTP 409; refresh before retrying"} =
      TrainingStudio.ApiClient.request(:post, "/experiments/#{id}/submit")
    assert view |> element("button[phx-value-action=cancel]") |> render_click() =~ "Confirmar"
    render_click(view, "confirm")
    assert render_click(view, "status") =~ "CANCELLED"
    render_click(view, "inspect", %{"kind" => "checkpoints"})
    assert render_async(view, 5000) =~ "Recuperar paso 20"
    assert view |> element("button[phx-click=ask_recover]") |> render_click() =~ "Checkpoint paso 20"
    assert view |> element("button[phx-click=confirm]") |> render_click() =~ "Recuperación enviada"
    assert render_click(view, "status") =~ "RUNNING"
    assert render(view) =~ "Intento 2"
    assert render(view) =~ "1001"
    render_click(view, "science_evidence")
    assert render_async(view, 5000) =~ "Registro científico HPC"
    render_click(view, "science_ingest", %{"number" => "2"})
    assert render_async(view, 5000) =~ "Sin evidencia"
    html = view |> form("#scan-profile-form", target_json: target_json, attempt_number: "2") |> render_submit()
    assert html =~ "Sin recomendación para el intento 2"
    assert html =~ "Sin observación local del runtime"
    refute has_element?(view, "#scan-profile-recommendation")

    render_click(view, "science_preview")
    assert render_async(view, 5000) =~ "SHA-256:"
    assert render_click(view, "science_queue") =~ "Estado de publicación: PENDING"
    assert render_click(view, "science_queue") =~ "Estado de publicación: PENDING"
    refute render(view) =~ token
  end
end
