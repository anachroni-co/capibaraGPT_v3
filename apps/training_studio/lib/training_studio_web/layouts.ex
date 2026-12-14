defmodule TrainingStudioWeb.Layouts do
  use Phoenix.Component
  def root(assigns) do
    ~H"""
    <!DOCTYPE html>
    <html lang="es">
      <head>
        <meta charset="utf-8"/>
        <meta name="viewport" content="width=device-width, initial-scale=1"/>
        <meta name="csrf-token" content={Plug.CSRFProtection.get_csrf_token()}/>
        <title>Capibara Training Studio</title>
        <link rel="stylesheet" href="/assets/studio.css"/>
        <script defer src="/vendor/phoenix/phoenix.js"></script>
        <script defer src="/vendor/live_view/phoenix_live_view.js"></script>
        <script defer src="/assets/studio.js"></script>
      </head>
      <body><%= @inner_content %></body>
    </html>
    """
  end
end
