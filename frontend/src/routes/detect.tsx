import { useMutation } from "@tanstack/react-query"
import { createFileRoute } from "@tanstack/react-router"
import { useState } from "react"

import { type DetectionPublic, DetectionsService } from "@/client"
import { Appearance } from "@/components/Common/Appearance"
import { LoadingButton } from "@/components/ui/loading-button"
import useCustomToast from "@/hooks/useCustomToast"
import { handleError } from "@/utils"

// Keep in step with DETECTION_MAX_CHARS in the backend
const MAX_CHARS = 10_000

export const Route = createFileRoute("/detect")({
  component: Detect,
  head: () => ({
    meta: [{ title: "Spot the Bot" }],
  }),
})

function Detect() {
  const [text, setText] = useState("")
  const { showErrorToast } = useCustomToast()

  const submit = useMutation({
    mutationFn: async (value: string) =>
      (await DetectionsService.createDetection({ body: { text: value } })).data,
    onError: handleError.bind(showErrorToast),
  })
  const check = useMutation({
    mutationFn: async (runId: string) =>
      (await DetectionsService.readDetection({ path: { run_id: runId } })).data,
    onError: handleError.bind(showErrorToast),
  })

  const runId = submit.data?.run_id

  // A verdict belongs to the text it was made from, so editing clears it
  const onTextChange = (value: string) => {
    setText(value)
    submit.reset()
    check.reset()
  }

  const onAnalyze = () => {
    check.reset()
    submit.mutate(text)
  }

  return (
    <div className="mx-auto flex min-h-svh w-full max-w-2xl flex-col gap-6 px-4 py-10">
      <header className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Spot the Bot</h1>
          <p className="text-muted-foreground text-sm">
            Paste some text to estimate whether a person or ChatGPT wrote it.
          </p>
        </div>
        <Appearance />
      </header>

      <div className="flex flex-col gap-2">
        <label htmlFor="detect-text" className="text-sm font-medium">
          Text to check
        </label>
        <textarea
          id="detect-text"
          data-testid="detect-text"
          className="border-input bg-background focus-visible:ring-ring/50 min-h-56 w-full rounded-md border p-3 text-sm outline-none focus-visible:ring-[3px]"
          placeholder="Paste a paragraph or more..."
          maxLength={MAX_CHARS}
          readOnly={submit.isPending}
          value={text}
          onChange={(event) => onTextChange(event.target.value)}
        />
        <p className="text-muted-foreground text-xs">
          {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}{" "}
          characters. Submitted text is saved to our database, so don't paste
          anything private.
        </p>
      </div>

      <div className="flex flex-wrap gap-3">
        <LoadingButton
          data-testid="analyze"
          loading={submit.isPending}
          disabled={!text.trim()}
          onClick={onAnalyze}
        >
          Analyze
        </LoadingButton>
        <LoadingButton
          data-testid="get-result"
          variant="outline"
          loading={check.isPending}
          disabled={!runId}
          onClick={() => runId && check.mutate(runId)}
        >
          Get result
        </LoadingButton>
      </div>

      <output className="block" data-testid="detect-output">
        {check.data ? (
          <Result result={check.data} />
        ) : runId ? (
          <p className="text-muted-foreground text-sm">
            Submitted. Press "Get result" to see the verdict.
          </p>
        ) : null}
      </output>

      <footer className="text-muted-foreground mt-auto border-t pt-4 text-xs">
        This model learned from answers written by people and by early-2023
        ChatGPT. It can be wrong, especially on other kinds of writing and newer
        AI models. Don't use it to judge anyone's work.
      </footer>
    </div>
  )
}

function Result({ result }: { result: DetectionPublic }) {
  if (result.status === "failed") {
    return <p className="text-destructive text-sm">{result.error}</p>
  }
  if (result.status !== "succeeded" || result.confidence == null) {
    return (
      <p className="text-muted-foreground text-sm">
        Still working. Press "Get result" again in a moment.
      </p>
    )
  }

  const percent = (result.confidence * 100).toFixed(1)
  return (
    <div className="bg-card flex flex-col gap-3 rounded-lg border p-5">
      <p className="text-xl font-semibold">
        {result.label === "ai" ? "Likely AI-written" : "Likely human-written"}
      </p>
      <div className="flex flex-col gap-1">
        <p className="text-sm">Model confidence: {percent}%</p>
        <div className="bg-muted h-2 overflow-hidden rounded-full">
          <div className="bg-primary h-full" style={{ width: `${percent}%` }} />
        </div>
      </div>
      <p className="text-muted-foreground text-xs">
        Model: {result.model_name} ({result.model_version})
      </p>
    </div>
  )
}
