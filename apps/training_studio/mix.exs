defmodule TrainingStudio.MixProject do
  use Mix.Project
  def project do
    [app: :training_studio, version: "0.1.0", elixir: "~> 1.17",
     start_permanent: Mix.env() == :prod, deps: deps()]
  end
  def application do
    [mod: {TrainingStudio.Application, []}, extra_applications: [:logger, :runtime_tools]]
  end
  defp deps do
    [{:phoenix, "~> 1.7.21"}, {:phoenix_live_view, "~> 1.0.17"},
     {:phoenix_html, "~> 4.2"}, {:plug_cowboy, "~> 2.7"},
     {:jason, "~> 1.4"}, {:req, "~> 0.5.0"}, {:floki, "~> 0.36", only: :test}]
  end
end
