
import textwrap
FIREWORKS_DISABLED = True
try:
    import fireworks.client
except ImportError:
    fireworks = None
from typing import Tuple
try:
    from fireworks.client.api import CompletionResponse
    import fireworks.client
except ImportError:
    CompletionResponse = object
    fireworks = None

############################ Fireworks ########################

#######################################
import os
import textwrap
from typing import Tuple
from dotenv import load_dotenv, find_dotenv

def load_env():
    _ = load_dotenv(find_dotenv())

def get_fireworks_api_key():
    load_env()
    fireworks_api_key = os.getenv("FIREWORKS_API_KEY")
    return fireworks_api_key
#############################################################

class LLM_eval:
    def __init__(self, model, **kwargs):
        self.model = model
        self.temp = kwargs.pop("temp", 0.7)  # 기본값
        self.response = None

        # Fireworks 비활성/미설치면 더미 모드
        if FIREWORKS_DISABLED or fireworks is None:
            self.response = "Dummy response (Fireworks disabled)"
            return

        # Fireworks 활성 모드
        api_key = get_fireworks_api_key()
        if not api_key:
            # 키가 없으면 안전하게 더미로
            self.response = "Dummy response (No FIREWORKS_API_KEY found)"
            return

        fireworks.client.api_key = api_key

    def eval(self, prompt, log_probs=False, verbose: bool=False, top_k: bool=True) -> None:
        # 더미 모드면 호출 안 하고 response만 유지
        if FIREWORKS_DISABLED or fireworks is None or isinstance(self.response, str):
            if verbose:
                to_print = textwrap.fill(prompt, 50, subsequent_indent="\t")
                print(f"Prompt:\n\t{to_print}")
                print(f"Response:\n\t{self.response}")
            return

        if verbose:
            to_print = textwrap.fill(prompt, 50, subsequent_indent="\t")
            print(f'Prompt:\n\t{to_print}')

        self.response = fireworks.client.Completion.create(
            model=self.model,
            prompt=prompt,
            echo=log_probs,
            max_tokens=0 if log_probs else 80,
            temperature=self.temp,
            logprobs=0,
            top_k=5 if top_k else None
        )

    def get_response(self) -> str:
        # 더미 모드면 문자열 그대로 반환
        if isinstance(self.response, str):
            return self.response
        return self.response.choices[0].text.strip()

    def get_response_reason(self) -> Tuple[str, str]:
        if isinstance(self.response, str):
            return (self.response, "dummy")
        return (
            self.response.choices[0].text.strip(),
            self.response.choices[0].finish_reason.strip(),
        )

    def print_response(self, char_width: int = 50, verbose: bool=True) -> None:
        if isinstance(self.response, str):
            print(self.response)
            return

        response = self.response.choices[0].text.strip()
        to_print = textwrap.fill(response, char_width, subsequent_indent="\t")
        print(f'Response:\n\t{to_print}' if verbose else to_print)

    def get_response_raw(self) -> CompletionResponse:
        return self.response

class LLM_pretrained(LLM_eval):
    def __init__(self, model="accounts/flowerai/models/mistral-7b", **kwargs) -> None:
        super().__init__(model, **kwargs)


class LLM_fl(LLM_eval):
    def __init__(self, model="accounts/flowerai/models/mistral-7b-fl", **kwargs) -> None:
        super().__init__(model, **kwargs)


class LLM_cen_partial(LLM_eval):
    def __init__(self, model="accounts/flowerai/models/mistral-7b-cen-10", **kwargs) -> None:
        super().__init__(model, **kwargs)


class LLM_cen(LLM_eval):
    def __init__(self, model="accounts/flowerai/models/mistral-7b-cen-100", **kwargs) -> None:
        super().__init__(model, **kwargs)

