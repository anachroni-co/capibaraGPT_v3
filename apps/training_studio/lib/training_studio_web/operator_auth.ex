defmodule TrainingStudioWeb.OperatorAuth do
  import Plug.Conn
  def init(opts), do: opts
  def call(conn, _opts) do
    password = System.get_env("STUDIO_PASSWORD", "")
    if byte_size(password) >= 32 do
      Plug.BasicAuth.basic_auth(conn, username: "operator", password: password)
    else
      conn |> send_resp(503, "Operator authentication not configured") |> halt()
    end
    |> mark_session()
  end
  defp mark_session(%Plug.Conn{halted: true} = conn), do: conn
  defp mark_session(conn), do: conn |> fetch_session() |> put_session("operator", true)
end
