#!/usr/bin/env python3
import argparse
import asyncio
import os
import sys

from anthropic import AsyncAnthropic
from google import genai
from google.genai import types

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

BASE_SYSTEM = (
    "Seja direto, técnico e rigoroso. Não enrole com introduções genéricas. "
    "Se houver incerteza ou trade-offs reais, exponha-os claramente."
)

CRITIQUE_SYSTEM = (
    "Você é um revisor técnico implacável. Analise a resposta do outro modelo "
    "para o prompt do usuário e liste objetivamente: (1) erros factuais ou de lógica, "
    "(2) casos de borda ignorados e (3) o que faltou para uma resposta excelente. "
    "Não reescreva a resposta inteira; foque apenas nos furos e melhorias."
)

SYNTHESIS_SYSTEM = (
    "Você é o árbitro final de um sistema multi-modelo. Sua tarefa é produzir "
    "UMA ÚNICA resposta superior fundindo os pontos fortes das respostas do Gemini e do Claude, "
    "incorporando as correções válidas das críticas (se houver) e descartando erros ou redundâncias. "
    "Responda diretamente ao usuário como uma entidade única. Só mencione divergências "
    "entre abordagens se elas forem genuinamente úteis para a decisão do usuário."
)


async def ask_gemini(client: genai.Client, prompt: str, system: str, temperature: float = 0.4) -> str:
    resp = await client.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
        ),
    )
    return (resp.text or "").strip()


async def ask_claude(client: AsyncAnthropic, prompt: str, system: str, temperature: float = 0.4) -> str:
    resp = await client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4096,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in resp.content if block.type == "text").strip()


async def run_fusion(prompt: str, deep: bool, judge: str, show_raw: bool) -> None:
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("Erro: GEMINI_API_KEY ou ANTHROPIC_API_KEY não carregadas no ambiente.")

    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    async with AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"]) as claude_client:
        print(
            f"[1/{'3' if deep else '2'}] Consultando {GEMINI_MODEL} e {CLAUDE_MODEL} em paralelo...",
            file=sys.stderr,
        )
        gemini_ans, claude_ans = await asyncio.gather(
            ask_gemini(gemini_client, prompt, BASE_SYSTEM),
            ask_claude(claude_client, prompt, BASE_SYSTEM),
        )

        gemini_critique = ""
        claude_critique = ""

        if deep:
            print("[2/3] Executando revisão cruzada (red-team)...", file=sys.stderr)
            gemini_critique, claude_critique = await asyncio.gather(
                ask_gemini(
                    gemini_client,
                    f"PROMPT ORIGINAL:\n{prompt}\n\nRESPOSTA DO CLAUDE PARA AUDITAR:\n{claude_ans}",
                    CRITIQUE_SYSTEM,
                    0.2,
                ),
                ask_claude(
                    claude_client,
                    f"PROMPT ORIGINAL:\n{prompt}\n\nRESPOSTA DO GEMINI PARA AUDITAR:\n{gemini_ans}",
                    CRITIQUE_SYSTEM,
                    0.2,
                ),
            )

        step_label = "[3/3]" if deep else "[2/2]"
        print(f"{step_label} Sintetizando resposta final (juiz: {judge})...\n", file=sys.stderr)

        synthesis_payload = (
            f"PROMPT ORIGINAL DO USUÁRIO:\n{prompt}\n\n"
            f"=== RESPOSTA DO GEMINI ===\n{gemini_ans}\n\n"
            f"=== RESPOSTA DO CLAUDE ===\n{claude_ans}\n"
        )
        if deep:
            synthesis_payload += (
                f"\n=== CRÍTICA DO GEMINI SOBRE O CLAUDE ===\n{gemini_critique}\n\n"
                f"=== CRÍTICA DO CLAUDE SOBRE O GEMINI ===\n{claude_critique}\n"
            )

        if judge == "gemini":
            final_answer = await ask_gemini(gemini_client, synthesis_payload, SYNTHESIS_SYSTEM, 0.3)
        else:
            final_answer = await ask_claude(claude_client, synthesis_payload, SYNTHESIS_SYSTEM, 0.3)

    if show_raw:
        print("=" * 60 + "\nRESPOSTA BRUTA — GEMINI\n\n" + gemini_ans)
        print("\n" + "=" * 60 + "\nRESPOSTA BRUTA — CLAUDE\n\n" + claude_ans)
        if deep:
            print("\n" + "=" * 60 + "\nCRÍTICA DO GEMINI SOBRE O CLAUDE\n\n" + gemini_critique)
            print("\n" + "=" * 60 + "\nCRÍTICA DO CLAUDE SOBRE O GEMINI\n\n" + claude_critique)
        print("\n" + "=" * 60 + "\nRESPOSTA FUNDIDA FINAL\n")

    print(final_answer)


def build_prompt(args_prompt: list[str]) -> str:
    cli_text = " ".join(args_prompt).strip()
    piped_text = "" if sys.stdin.isatty() else sys.stdin.read().strip()
    if piped_text and cli_text:
        return f"{cli_text}\n\n---\nCONTEÚDO ANEXADO:\n{piped_text}"
    if cli_text:
        return cli_text
    if piped_text:
        return piped_text
    sys.exit('Uso: fusion [--deep] [--judge claude|gemini] [--show-raw] "seu prompt"')


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusão Gemini + Claude")
    parser.add_argument("prompt", nargs="*", help="Prompt para os modelos")
    parser.add_argument("--deep", action="store_true", help="Ativa revisão cruzada")
    parser.add_argument("--judge", choices=["claude", "gemini"], default="claude")
    parser.add_argument("--show-raw", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_fusion(build_prompt(args.prompt), args.deep, args.judge, args.show_raw))


if __name__ == "__main__":
    main()
