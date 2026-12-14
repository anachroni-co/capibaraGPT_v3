defmodule TrainingStudio.ApiClient do
  @moduledoc "Server-side API client. Never forwards the bearer token to browser code."
  def request(method, path, body \\ nil) do
    base = System.get_env("TRAINING_API_URL", "http://127.0.0.1:8890")
    token = System.fetch_env!("TRAINING_API_TOKEN")
    opts = [method: method, url: String.trim_trailing(base, "/") <> path,
      headers: [{"authorization", "Bearer " <> token}], retry: false,
      redirect: false, receive_timeout: 45_000]
    opts = if is_nil(body), do: opts, else: Keyword.put(opts, :json, body)
    opts = Keyword.merge(opts, Application.get_env(:training_studio, :api_request_options, []))
    case Req.request(opts) do
      {:ok, %{status: status, body: result}} when status in 200..299 -> {:ok, result}
      {:ok, %{status: status}} -> {:error, "API HTTP #{status}; refresh before retrying"}
      {:error, _} -> {:error, "API unavailable; outcome may be uncertain"}
    end
  rescue
    _ -> {:error, "API configuration or connection error"}
  end
end
