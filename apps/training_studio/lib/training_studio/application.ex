defmodule TrainingStudio.Application do
  use Application
  def start(_type, _args) do
    Supervisor.start_link(
      [{Phoenix.PubSub, name: TrainingStudio.PubSub}, TrainingStudioWeb.Endpoint],
      strategy: :one_for_one, name: TrainingStudio.Supervisor)
  end
end
