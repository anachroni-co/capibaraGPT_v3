defmodule TrainingStudio.ApiClientTest do
  use ExUnit.Case, async: false
  test "missing credentials fail closed" do
    old = System.get_env("TRAINING_API_TOKEN")
    System.delete_env("TRAINING_API_TOKEN")
    on_exit(fn -> if old, do: System.put_env("TRAINING_API_TOKEN", old) end)
    assert {:error, _} = TrainingStudio.ApiClient.request(:get, "/clusters")
  end
end
