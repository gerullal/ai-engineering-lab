#from supabase import create_client, Client, supabase
import datetime
from pinecone import Pinecone, ServerlessSpec
from typing import List, Tuple, Dict, Optional, Any
import os
from openai import OpenAI
import pandas as pd
from pydantic import BaseModel, Field   


#url: str = os.environ.get("SUPABASE_URL")
#key: str = os.environ.get("SUPABASE_KEY")
#supabase: Client = create_client(url, key)

client = OpenAI(api_key="")
pc = Pinecone(api_key="")

ENGINE = "text-embedding-3-small"
INDEX_NAME = "semantic-search-rag"
NAMESPACE = "default"

index = pc.Index(name=INDEX_NAME)

class OpenAIChatLLM(BaseModel):
    model: str="gpt-4o"
    temperature: float=0.0

    def generate(self, prompt:str, stop: List[str] = None):
        response = client.responses.create(
            model=self.model,
            temperature=self.temperature,
            input=[{"role": "user", "content": prompt}],
            #stop=stop
        )
        return response.output_text

def get_embedding(text, engine=ENGINE):
    response = client.embeddings.create(
        model=engine,
        input=[text]
    )
    return response.data[0].embedding  


def query_from_picone(query, top_k=1, include_metadata=True):
    query_embedding = get_embedding(query, engine=ENGINE)
    
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=NAMESPACE,
        include_metadata=include_metadata
    )
    return response['matches']  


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



# region

r = RagBot(llm=OpenAIChatLLM(temperature=0, model="gpt-5.4"), stop_pattern=["END"], verbose=False)
#print(r.run("who can apply to get social security benefits as survivor?"))
#print(r.run("My name is German"))
#print(r.run("Must I pay taxes on Social Security benefits"))
#print("NEXT QUESTION")
#print(r.run("What are the thresholds again ?"))
#print("NEXT QUESTION")
#print(r.run("Do you remember my original question and your answer ?"))
#print("NEXT QUESTION")
#print(r.run("Do you know my name ?"))

#print(r.run("who is the president of Costa Rica?"))


#print(query_from_picone("social security taxes")[0]['metadata']['text'])
#print(len(get_embedding("hi")))
#c=OpenAIChatLLM()
#print(c.generate("hi"))

# endregion