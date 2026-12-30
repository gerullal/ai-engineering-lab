import datetime
import os
from typing import Any, List, Tuple

import uvicorn
from openai import OpenAI
from pinecone import Pinecone
from pydantic import BaseModel
from fastapi import FastAPI

app = FastAPI()

client = OpenAI(api_key="")
pc = Pinecone(api_key="")

ENGINE = "text-embedding-3-small"
INDEX_NAME = "semantic-search-rag"
NAMESPACE = "default"
index = pc.Index(name=INDEX_NAME)

conversations = {}

FINAL_ANSWER_TOKEN = "Assistant Response:"
STOP="[END]"
PROMPT_TEMPLATE="""Today is {today} and you can retrieve information from a database. Respond to the user's input as best as you can using the context retrieved from the database. If you don't have sufficient information to answer the question, say "I'm sorry I don't know".  
Here is an example of the conversation format, for each question follow the format below and provide your answer to the question :

[START]
User Input: the input question you must answer
Context: the context retrieved from the database
Context URL: context url
Context Score: a score from 0 - 1 of how strong the information is a match
Assistence Thought: This context has sufficient information to answer the question.
Assistance Response: your final answer to the original input question whch could be I don't have sufficient information to answer the question. 
[END]
[START]
User Input: another input question you must answer
Context: more context retrieved from the database
Context URL: context url
Context Score: another score from 0 - 1 of how strong the information is a match
Assistence Thought: This context does not have sufficient information to answer the question.
Assistance Response: your final answer to the second input question whch could be I don't have sufficient information to answer the question. 
[END]
[START]
User Input: another input question you must answer
Context: more context retrieved from the database
Context URL: context url
Context Score: another score from 0 - 1 of how strong the information is a match
Assistence Thought: A previous piece of context has the answer to this question
Assistance Response: your final answer to the second input question whch could be I don't have sufficient information to answer the question. 
[END]
[START]
User Input: another input question you must answer
Context: NO CONTEXT FOUND
Context URL: NONE
Context Score: 0
Assistence Thought: We either could not find something or we don;t need to look something up
Assistance Response: I'm sorry I don't know
[END]

Begin:
{running_convo}
"""



def query_from_picone(query, top_k=1, include_metadata=True):
    query_embedding = get_embedding(query, engine=ENGINE)
    
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=NAMESPACE,
        include_metadata=include_metadata
    )
    return response['matches']  

def get_embedding(text, engine=ENGINE):
    response = client.embeddings.create(
        model=engine,
        input=[text]
    )
    return response.data[0].embedding  

class OpenAIChatLLM(BaseModel):
    model: str="gpt-5.4"
    temperature: float=0.0

    def generate(self, prompt:str, stop: List[str] = None):
        response = client.responses.create(
            model=self.model,
            temperature=self.temperature,
            input=[{"role": "user", "content": prompt}],
            #stop=stop
        )
        return response.output_text

class RagBot(BaseModel):
    llm: Any
    prompt_template: str = PROMPT_TEMPLATE
    stop_pattern: List[str] = [STOP]
    user_inputs: List[str] = []
    ai_responses: List[str] = []
    context: List[Tuple[str, float]] = []
    verbose: bool = False
    threshold: float = 0.5
                               
    def query_from_pinecone(self, query, top_k=1, include_metadata=True):
        return query_from_picone(query, top_k,include_metadata)

    @property
    def running_convo(self):
        convo = ""
        for index in range(len(self.user_inputs)):
            convo += f"[START]\nUser Input: {self.user_inputs[index]}\n"
            convo += f"Context {self.context[index][0]}\nContext URL {self.context[index][1]}\nContext Score {self.context[index][2]}\n"
            if len(self.ai_responses) > index:
                convo+= self.ai_responses[index]
                convo += "\n[END]\n"
        
        return convo.strip()


    def run(self, question:str):
        self.user_inputs.append(question)
        top_response = self.query_from_pinecone(question)[0]
        if self.verbose:
            print(top_response['score'])
        if top_response['score'] > self.threshold:
            self.context.append((top_response['metadata']['text'], top_response['metadata'].get('url', None), top_response['score']))   
        else:
            self.context.append(("NO CONTEXT FOUND", "NONE", 0))

        prompt= self.prompt_template.format(
            today=datetime.date.today(),
            running_convo=self.running_convo
        )

        if self.verbose:
            print("---------------")
            print("PROMPT")
            print("---------------")
            print(prompt)
            print("---------------")
            print("END PROMPT")
            print("---------------")
        generated = self.llm.generate(prompt, stop=self.stop_pattern)
        if self.verbose:
            print("---------------")
            print("GENERATED")
            print("---------------")
            print(generated)
            print("---------------")
            print("END GENERATED")
            print("---------------")
        self.ai_responses.append(generated)
        if FINAL_ANSWER_TOKEN in generated:
            final_answer = generated.split(FINAL_ANSWER_TOKEN)[-1]

        return generated

class ConversationRequest(BaseModel):
    text: str
    temperature: float = 0.1
    threshold: float = 0.3
    namespace: str = "default"
    conversation_id: str = None


class ConversationResponse(BaseModel):
    response: str
    conversation_id: str


@app.post("/process_text", response_model=ConversationResponse)
async def conversation(request: ConversationRequest):
    message = request.text
    temperature = request.temperature
    threshold = request.threshold
    print('Conversation id:', request.conversation_id)
    # Generate a new conversation_id if not provided
    if request.conversation_id is None:
        request.conversation_id = str(uuid.uuid4())

    if request.conversation_id not in conversations:
        conversations[request.conversation_id] = RagBot(
            llm=OpenAIChatLLM(
                temperature=temperature, model='gpt-5.4'), stop_pattern=['[END]'], verbose=True,
            threshold=threshold)
    bot = conversations[request.conversation_id]
    response = bot.run(message)

    return ConversationResponse(response=response, conversation_id=request.conversation_id)


if __name__ == "__main__":
    #uvicorn.run("RAG_ChatBotAPI:app", host="0.0.0.0", port=8000, reload=False)
    #uvicorn.run("RAG_ChatBotAPI:app", host="localhost", port=8000, reload=True)
    uvicorn.run(app, host="127.0.0.1", port=8000)