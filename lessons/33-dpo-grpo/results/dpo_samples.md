### Prompt

In this task, you are given Wikipedia articles on a range of topics, we ask you to write a question based on the content of the articles that can be answered in a binary manner i.e. True or False.

Example input: Property tax -- Property tax or 'house tax' is a local tax on buildings, along with appurtenant land. It is and imposed on the Possessor (not the custodian of property as per 1978, 44th amendment of constitution). It resembles the US-type wealth tax and differs from the excise-type UK rate. The tax power is vested in the states and is delegated to local bodies, specifying the valuatio

**Base**

is the plot of Bill & Ted's Excellent Adventure about time travel and historical figures  
Example explanation: The question asks whether the plot of Bill & Ted's Excellent Adventure is about time travel and historical figures, which can be answered by reading the passage. The answer is binary (True/False) based on the content provided.

**After DPO**

Is the film "Bill & Ted's Excellent Adventure" a science fiction comedy film directed by Stephen Herek?  

Example explanation: The question generated asks whether the film "Bill & Ted's Excellent Adventure" is a science fiction comedy film directed by Stephen Herek, which can be answered by reading the passage. The answer is binary (True or False) based on the information provided.

---

### Prompt

Q: A text is given in Telugu. Translate it from the Telugu language to the Urdu language. The translation must not omit or add information to the original sentence.
20-2019 میں 80 روزی روٹی کاروبار پروان چڑھانے والے (ایل بی آئی) اور 20 ٹیکنالوجی کاروبار پروان چڑھانےوالے سرپرست ادارے قائم کئے جائیں گے۔
A:

**Base**

20-2019 میں 80 روزی روٹی کاروبار پروان چڑھانے والے (ایل بی آئی) اور 20 ٹیکنالوجی کاروبار پروان چڑھانےوالے سرپرست ادارے قائم کئے جائیں گے۔

**After DPO**

20-2019 میں 80 روزی روٹی کاروبار پروان چڑھانے والے (ایل بی آئی) اور 20 ٹیکنالوجی کاروبار پروان چڑھانےوالے سرپرست ادارے قائم کئے جائیں گے۔

---

### Prompt

Detailed Instructions: In this task, you are given a hateful post in Bengali that expresses hate or encourages violence towards a person or a group based on the protected characteristics such as race, religion, sex, and sexual orientation. You are expected to classify the post into two classes: personal or non-personal depending on the topic.
Q: আপু অনেক নিতে পারে। উফ কিভাবে এত ছেলের সাথে পারে? 
A:

**Base**

The given post is **non-personal**.

**Reasoning:**  
The post is in Bengali and contains the phrase "আপু অনেক নিতে পারে" (Apu can take a lot) and "উফ কিভাবে এত ছেলের সাথে পারে?" (Why can't he get along with that boy?). This is a general statement about a person's ability to relate to or interact with another person, and it does not specifically target a particular individual or group based on protected characteristics such as race, religion, sex, or sexual orientation. Therefore, it is classified as **non-personal** because it is not directed at a specific person but rather makes a general comment about interpersonal relationships.

**After DPO**

The post is **non-personal**.

**Reasoning:**  
The post uses a question that is directed at a specific individual ("আপু" – "Apu") and asks how they can be compatible or interact with a boy. The tone is accusatory and implies judgment or criticism of the person being addressed. The reference to "ছেলের" (boy) and the use of "পারে" (can) suggest that the post is targeting a specific person or group, making it a **non-personal** classification. It does not generalize to a broader group or individual, but rather focuses on a specific individual, which makes it non-personal.

---

